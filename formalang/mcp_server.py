"""FormaLang v1.1.0 zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

from .ai_sdk import FormaAgentSDK
from .bom import check_assembly_interference, generate_bom
from .brep_adapter import compute_precision_metrology
from .diagnostics import FormaError, SecurityIOError
from .eval import GeometryEvaluator
from .drawing import export_drawing_dxf, export_drawing_svg
from .export import export_glb, export_obj, export_step, export_stl
from .sema import SemanticCompiler

MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "forma_inspect",
        "description": "Compile and inspect a .forma model, returning revision hash, parameters, sockets, dimensions, mass, and interference status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "description": "Path to a .forma source file"},
                "entry": {"type": "string", "description": "Optional entry model name"},
            },
            "required": ["file"],
        },
    },
    {
        "name": "forma_patch",
        "description": "Apply a transactional forma.patch/0.1 edit with SHA-256 revision lock and automatic rollback on constraint/collision failure.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "patch": {"type": "object"},
                "write": {"type": "boolean", "default": False},
                "require_no_interference": {"type": "boolean", "default": True},
            },
            "required": ["file", "patch"],
        },
    },
    {
        "name": "forma_solve_param",
        "description": "Deterministically solve a length parameter to hit a target mass (g), volume (cm3), or dimension (mm).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "parameter": {"type": "string"},
                "metric": {"type": "string", "enum": ["mass_g", "volume_cm3", "dim_x_mm", "dim_y_mm", "dim_z_mm"]},
                "target_value": {"type": "number"},
                "min_val": {"type": "number"},
                "max_val": {"type": "number"},
                "unit": {"type": "string", "default": "mm"},
            },
            "required": ["file", "parameter", "metric", "target_value", "min_val", "max_val"],
        },
    },
    {
        "name": "forma_bom",
        "description": "Generate a forma.bom/0.5 Bill of Materials with per-part dimensions, volume, area, material density, and mass.",
        "inputSchema": {
            "type": "object",
            "properties": {"file": {"type": "string"}, "entry": {"type": "string"}},
            "required": ["file"],
        },
    },
    {
        "name": "forma_metrology",
        "description": "Compute exact centre of mass, 3x3 inertia tensor, principal moments, and B-Rep tessellation audit.",
        "inputSchema": {
            "type": "object",
            "properties": {"file": {"type": "string"}, "entry": {"type": "string"}},
            "required": ["file"],
        },
    },
    {
        "name": "forma_check_interference",
        "description": "Check all part pairs in a multi-part .forma assembly for bounding-box overlap and minimum clearance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "tolerance_mm": {"type": "number", "default": 0.01},
                "entry": {"type": "string"},
            },
            "required": ["file"],
        },
    },
    {
        "name": "forma_export",
        "description": "Export a verified .forma model to glb, step, obj, or stl.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "format": {"type": "string", "enum": ["glb", "step", "obj", "stl"]},
                "out": {"type": "string"},
                "entry": {"type": "string"},
            },
            "required": ["file", "format", "out"],
        },
    },
    {
        "name": "forma_drawing",
        "description": "Export a 2D multi-view orthographic engineering drawing as an ISO A3 SVG sheet or 1:1 SI mm AutoCAD R12 DXF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "format": {"type": "string", "enum": ["svg", "dxf"], "default": "svg"},
                "out": {"type": "string"},
                "entry": {"type": "string"},
            },
            "required": ["file", "out"],
        },
    },
]


class FormaMCPServer:
    """Stateless JSON-RPC 2.0 MCP server callable directly in tests or over stdio."""

    def __init__(self, allowed_roots: Optional[List[Path]] = None) -> None:
        self.sdk = FormaAgentSDK()
        self.compiler = SemanticCompiler()
        self.evaluator = GeometryEvaluator()
        roots = allowed_roots if allowed_roots is not None else [Path.cwd()]
        self.allowed_roots: List[Path] = [Path(r).resolve() for r in roots]

    def _resolve_safe_path(self, raw_path: str, must_exist: bool = False) -> Path:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise SecurityIOError("E5022", "Path argument must be a non-empty string")
        if "\x00" in raw_path or "://" in raw_path:
            raise SecurityIOError("E5022", f"Invalid or remote path rejected by MCP sandbox: {raw_path!r}")
        raw = Path(raw_path)
        if not raw.is_absolute():
            candidate = self.allowed_roots[0] / raw
        else:
            candidate = raw
        if candidate.is_symlink():
            raise SecurityIOError("E5022", f"Symlink path rejected by MCP sandbox: {raw_path}")
        resolved = candidate.resolve(strict=must_exist)
        if not any(resolved.is_relative_to(root) for root in self.allowed_roots):
            raise SecurityIOError(
                "E5022",
                f"Path outside allowed MCP workspace roots rejected: {raw_path}",
            )
        return resolved

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fp = self._resolve_safe_path(args["file"], must_exist=True)
        src = fp.read_text(encoding="utf-8")
        entry = args.get("entry")

        if name == "forma_inspect":
            return self.sdk.inspect_source(src, filename=str(fp), entry=entry)

        if name == "forma_patch":
            res = self.sdk.apply_verified_patch(
                src,
                args["patch"],
                filename=str(fp),
                entry=entry,
                require_no_interference=bool(args.get("require_no_interference", True)),
            )
            if res.ok and args.get("write") and res.patched_source is not None:
                tmp = fp.with_suffix(fp.suffix + ".tmp")
                tmp.write_text(res.patched_source, encoding="utf-8")
                tmp.replace(fp)
            return res.to_dict()

        if name == "forma_solve_param":
            res = self.sdk.solve_parameter_goal(
                src,
                parameter=args["parameter"],
                metric=args["metric"],
                target_value=float(args["target_value"]),
                min_val=float(args["min_val"]),
                max_val=float(args["max_val"]),
                unit=str(args.get("unit", "mm")),
                filename=str(fp),
                entry=entry,
            )
            return {k: v for k, v in res.items() if k != "patched_source"}

        fir = self.compiler.compile_source(src, filename=str(fp), entry=entry)
        rep = self.evaluator.evaluate(fir)

        if name == "forma_bom":
            return generate_bom(rep)
        if name == "forma_metrology":
            return compute_precision_metrology(rep)
        if name == "forma_check_interference":
            return check_assembly_interference(rep, tolerance_mm=float(args.get("tolerance_mm", 0.01)))
        if name == "forma_drawing":
            fmt = str(args.get("format", "svg"))
            out_p = self._resolve_safe_path(args["out"], must_exist=False)
            p = export_drawing_dxf(rep, out_p) if fmt == "dxf" else export_drawing_svg(rep, out_p)
            return {"status": "ok", "format": fmt, "output": str(p), "file_bytes": p.stat().st_size}
        if name == "forma_export":
            fmt = args["format"]
            out_p = self._resolve_safe_path(args["out"], must_exist=False)
            if fmt == "glb":
                p, man = export_glb(rep, out_p)
                return {"status": "ok", "format": "glb", "output": str(p), "manifest": str(man)}
            if fmt == "step":
                p = export_step(rep, out_p)
                return {"status": "ok", "format": "step", "output": str(p)}
            if fmt == "obj":
                p, side = export_obj(rep, out_p)
                return {"status": "ok", "format": "obj", "output": str(p), "units_sidecar": str(side)}
            if fmt == "stl":
                p, side = export_stl(rep, out_p)
                return {"status": "ok", "format": "stl", "output": str(p), "units_sidecar": str(side)}
            raise ValueError(f"Unsupported export format '{fmt}'")

        raise KeyError(f"Unknown MCP tool '{name}'")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "forma-mcp", "version": "1.2.0"},
                },
            }

        if method in ("notifications/initialized", "initialized"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except (FormaError, KeyError, ValueError, OSError) as exc:
                err_text = exc.diagnostic.format_human() if isinstance(exc, FormaError) else str(exc)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": err_text}],
                        "isError": True,
                    },
                }

        if req_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
        for line in inp:
            s = line.strip()
            if not s:
                continue
            try:
                req = json.loads(s)
            except json.JSONDecodeError:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                out.write(json.dumps(err_resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(req)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()

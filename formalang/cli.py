"""FormaLang v0.2 headless CLI implementing Section 11 commands, .formapack, and exit codes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .diagnostics import ExitCode, FormaError
from .eval import GeometryEvaluator
from .ai_sdk import FormaAgentSDK, export_agent_tool_schemas
from .bom import bom_to_csv, check_assembly_interference, generate_bom
from .brep_adapter import compute_precision_metrology
from .drawing import export_drawing_dxf, export_drawing_svg, validate_dxf
from .export import export_glb, export_obj, export_step, export_stl, pack_formapack, validate_glb, validate_step, verify_formapack
from .fir import FIRDocument
from .geometry import GeometryBudget
from .patch import preview_patch, source_revision_id
from .preview import generate_html_preview
from .lsp import FormaLSPServer
from .mcp_server import FormaMCPServer
from .sema import SemanticCompiler
from .studio import generate_standalone_studio_html, serve_studio
from .syntax import format_document, parse_source

STARTER_TABLE = """@version 0.2;
model table {
  param width: length = 1200mm;
  param depth: length = 600mm;
  param height: length = 750mm;
  param leg: length = 50mm;

  let t = 40mm;
  let inset = 50mm;
  let leg_h = height - t;
  require height > t;
  require width > 2 * (inset + leg);
  require depth > 2 * (inset + leg);

  shape slab = move(box(width, depth, t), (0mm, 0mm, leg_h + t / 2));
  shape leg_shape = box(leg, leg, leg_h);
  let x = width / 2 - inset - leg / 2;
  let y = depth / 2 - inset - leg / 2;

  shape a = move(leg_shape, (x, y, leg_h / 2));
  shape b = move(leg_shape, (-x, y, leg_h / 2));
  shape c = move(leg_shape, (-x, -y, leg_h / 2));
  shape d = move(leg_shape, (x, -y, leg_h / 2));
  shape assembly = group([slab, a, b, c, d]);

  slot slab = "wood";
  slot leg_shape = "wood";
  socket top_center = (0mm, 0mm, height);
  output assembly;
}
"""


def _read_text(path: Path) -> str:
    if not path.is_file():
        print(f"error[E5010]: File not found: {path}", file=sys.stderr)
        sys.exit(int(ExitCode.IO_OR_PERMISSION_ERROR))
    return path.read_text(encoding="utf-8")


def _emit(payload: dict, as_json: bool, human_line: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(human_line)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="forma", description="FormaLang v0.2 AI-native 3D modelling CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a new FormaLang project")
    p_init.add_argument("name")

    p_check = sub.add_parser("check", help="Parse, type-check, and validate a .forma file")
    p_check.add_argument("file", type=Path)
    p_check.add_argument("--entry", default=None)
    p_check.add_argument("--json", action="store_true")

    p_comp = sub.add_parser("compile", help="Compile .forma source to versioned .fir graph")
    p_comp.add_argument("file", type=Path)
    p_comp.add_argument("--entry", default=None)
    p_comp.add_argument("--out", type=Path, required=True)
    p_comp.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("export", help="Compile, evaluate, and export 3D asset (glb, obj, stl, step)")
    p_exp.add_argument("file", type=Path)
    p_exp.add_argument("--entry", default=None)
    p_exp.add_argument("--format", choices=["glb", "obj", "stl", "step"], default="glb")
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--max-triangles", type=int, default=1_000_000)
    p_exp.add_argument("--prefer-occt", action="store_true", help="Prefer analytic Open CASCADE B-Rep for STEP when OCP is installed")
    p_exp.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Inspect a compiled .fir file")
    p_insp.add_argument("file", type=Path)
    p_insp.add_argument("--json", action="store_true")

    p_val = sub.add_parser("validate", help="Validate an exported .glb file")
    p_val.add_argument("file", type=Path)
    p_val.add_argument("--json", action="store_true")

    p_pack = sub.add_parser("pack", help="Create a portable content-addressed .formapack bundle")
    p_pack.add_argument("file", type=Path)
    p_pack.add_argument("--entry", default=None)
    p_pack.add_argument("--out", type=Path, required=True)
    p_pack.add_argument("--json", action="store_true")

    p_vpack = sub.add_parser("verify-pack", help="Verify security and SHA-256 digests of a .formapack bundle")
    p_vpack.add_argument("file", type=Path)
    p_vpack.add_argument("--json", action="store_true")

    p_prev = sub.add_parser("preview", help="Generate offline interactive 3D HTML preview")
    p_prev.add_argument("file", type=Path)
    p_prev.add_argument("--entry", default=None)
    p_prev.add_argument("--out", type=Path, default=None)

    p_patch = sub.add_parser("patch", help="Preview or apply a transactional .formapatch.json")
    patch_sub = p_patch.add_subparsers(dest="patch_cmd", required=True)
    for sub_name in ("preview", "apply"):
        sp = patch_sub.add_parser(sub_name)
        sp.add_argument("file", type=Path)
        sp.add_argument("patch_file", type=Path)
        sp.add_argument("--entry", default=None)
        sp.add_argument("--json", action="store_true")

    p_bom = sub.add_parser("bom", help="Generate parametric Bill of Materials (JSON or CSV) with mass metrology")
    p_bom.add_argument("file", type=Path)
    p_bom.add_argument("--entry", type=str, default=None)
    p_bom.add_argument("--format", choices=["json", "csv"], default="json")
    p_bom.add_argument("--out", type=Path, default=None)

    p_int = sub.add_parser("check-interference", help="Check multi-part assembly for bounding-box interference and clearance")
    p_int.add_argument("file", type=Path)
    p_int.add_argument("--entry", type=str, default=None)
    p_int.add_argument("--tolerance-mm", type=float, default=0.01)
    p_int.add_argument("--json", action="store_true")

    p_met = sub.add_parser("metrology", help="Compute exact centre of mass, inertia tensor, and B-Rep tessellation audit")
    p_met.add_argument("file", type=Path)
    p_met.add_argument("--entry", type=str, default=None)
    p_met.add_argument("--json", action="store_true")

    p_sol = sub.add_parser("solve-param", help="Deterministically solve a length parameter to hit a target mass, volume, or dimension")
    p_sol.add_argument("file", type=Path)
    p_sol.add_argument("--param", required=True)
    p_sol.add_argument("--metric", choices=["mass_g", "volume_cm3", "dim_x_mm", "dim_y_mm", "dim_z_mm"], required=True)
    p_sol.add_argument("--target", type=float, required=True)
    p_sol.add_argument("--min", dest="min_val", type=float, required=True)
    p_sol.add_argument("--max", dest="max_val", type=float, required=True)
    p_sol.add_argument("--unit", default="mm")
    p_sol.add_argument("--apply", action="store_true")
    p_sol.add_argument("--entry", type=str, default=None)
    p_sol.add_argument("--json", action="store_true")

    sub.add_parser("agent-schema", help="Output MCP/function-calling JSON tool schemas for AI agents")

    p_drw = sub.add_parser("drawing", help="Export 2D multi-view orthographic engineering drawing (ISO A3 SVG or R12 DXF)")
    p_drw.add_argument("file", type=Path)
    p_drw.add_argument("--format", choices=["svg", "dxf"], default="svg")
    p_drw.add_argument("--out", type=Path, required=True)
    p_drw.add_argument("--entry", type=str, default=None)
    p_drw.add_argument("--json", action="store_true")

    p_fmt = sub.add_parser("fmt", help="Format a .forma source file canonically")
    p_fmt.add_argument("file", type=Path)
    p_fmt.add_argument("--write", action="store_true")

    p_dom = sub.add_parser("domain", help="Generate a parametric domain asset (human, animal, bird, fish, armchair, coupe) to GLB")
    p_dom.add_argument("kind", choices=["human", "animal", "bird", "fish", "armchair", "coupe"])
    p_dom.add_argument("--out", type=Path, required=True)
    p_dom.add_argument("--json", action="store_true")

    sub.add_parser("lsp", help="Start FormaLang v1.3.0 JSON-RPC Language Server over stdio")
    sub.add_parser("mcp", help="Start FormaLang JSON-RPC 2.0 MCP tool server over stdio")
    p_studio = sub.add_parser("studio", help="Start FormaStudio v1.3.0 loopback live editor or export standalone HTML")
    p_studio.add_argument("file", type=Path, nargs="?")
    p_studio.add_argument("--entry", default=None)
    p_studio.add_argument("--port", type=int, default=8765)
    p_studio.add_argument("--standalone-out", type=Path, default=None)

    args = parser.parse_args(argv)

    try:
        if args.cmd == "init":
            proj = Path(args.name)
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "table.forma").write_text(STARTER_TABLE, encoding="utf-8")
            (proj / "forma.project.json").write_text(
                json.dumps({"name": args.name, "forma_version": "1.3.0", "entry": "table.forma"}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Initialized FormaLang v1.3.0 project in {proj}/")
            return int(ExitCode.OK)

        if args.cmd == "check":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            summary = rep.to_summary_dict()
            summary["revision"] = source_revision_id(src)
            _emit(
                summary,
                args.json,
                f"OK {fir.model_name} ({rep.representation}): {rep.total_triangles} tris, "
                f"dims={[round(d, 2) for d in summary['dimensions_mm']]} mm, vol={summary['volume_mm3']:.2f} mm3",
            )
            return int(ExitCode.OK)

        if args.cmd == "compile":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(fir.to_json(indent=2) + "\n", encoding="utf-8")
            _emit(
                {"status": "ok", "fir_path": str(args.out), "graph_hash": fir.graph_hash, "nodes": len(fir.nodes)},
                args.json,
                f"Compiled {fir.model_name} -> {args.out} ({len(fir.nodes)} nodes, hash={fir.graph_hash[:12]})",
            )
            return int(ExitCode.OK)

        if args.cmd == "export":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator(budget=GeometryBudget(max_triangles=args.max_triangles)).evaluate(fir)
            if args.format == "glb":
                out_p, man_p = export_glb(rep, args.out)
                payload = {"status": "ok", "format": "glb", "output": str(out_p), "manifest": str(man_p), "summary": rep.to_summary_dict()}
            elif args.format == "obj":
                out_p, side_p = export_obj(rep, args.out)
                payload = {"status": "ok", "format": "obj", "output": str(out_p), "units_sidecar": str(side_p)}
            elif args.format == "stl":
                out_p, side_p = export_stl(rep, args.out)
                payload = {"status": "ok", "format": "stl", "output": str(out_p), "units_sidecar": str(side_p)}
            elif args.format == "step":
                out_p = export_step(rep, args.out, prefer_occt=args.prefer_occt)
                payload = {"status": "ok", "format": "step", "output": str(out_p), "summary": rep.to_summary_dict()}
            else:
                return int(ExitCode.UNSUPPORTED_FORMAT_OR_BACKEND)
            _emit(payload, args.json, f"Exported {fir.model_name} ({args.format.upper()}) -> {out_p} ({rep.total_triangles} tris)")
            return int(ExitCode.OK)

        if args.cmd == "inspect":
            fir = FIRDocument.from_dict(json.loads(_read_text(args.file)))
            info = {
                "schema_version": fir.schema_version,
                "model_name": fir.model_name,
                "output_node": fir.output_node_name,
                "graph_hash": fir.graph_hash,
                "node_count": len(fir.nodes),
                "parameters": fir.parameters,
                "sockets": fir.sockets,
                "operations": [f"{n.name}: {n.operation_kind} -> {n.representation}" for n in fir.nodes],
            }
            _emit(info, args.json, json.dumps(info, indent=2))
            return int(ExitCode.OK)

        if args.cmd == "validate":
            if args.file.suffix.lower() == ".dxf":
                res = validate_dxf(args.file)
                _emit(res, args.json, f"DXF {'VALID' if res['valid'] else 'INVALID'}: {args.file} ({res['line_count']} lines, layers={res['layers']})")
            elif args.file.suffix.lower() in (".step", ".stp"):
                res = validate_step(args.file)
                _emit(
                    res,
                    args.json,
                    f"STEP {'VALID' if res['valid'] else 'INVALID'}: {args.file} "
                    f"({res['solid_count']} solids, {res['face_count']} faces, {res['entity_count']} entities, {res['file_bytes']} bytes)",
                )
            else:
                res = validate_glb(args.file)
                _emit(
                    res,
                    args.json,
                    f"GLB {'VALID' if res['valid'] else 'INVALID'}: {args.file} "
                    f"({res['node_count']} nodes, {res['total_triangles']} tris, uvs={res['has_uvs']}, {res['file_bytes']} bytes)",
                )
            return int(ExitCode.OK if res["valid"] else ExitCode.GEOMETRY_OR_VALIDATION_ERROR)

        if args.cmd == "pack":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            out_p = pack_formapack(args.file, rep, args.out)
            _emit({"status": "ok", "pack": str(out_p), "model_name": fir.model_name}, args.json, f"Packed {fir.model_name} -> {out_p}")
            return int(ExitCode.OK)

        if args.cmd == "verify-pack":
            res = verify_formapack(args.file)
            _emit(res, args.json, f"FORMAPACK VALID: {args.file} ({res['model_name']}, {res['file_count']} files)")
            return int(ExitCode.OK)

        if args.cmd == "preview":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            out_html = args.out or args.file.with_suffix(".preview.html")
            generate_html_preview(rep, out_html, source_text=src)
            print(f"Generated offline 3D preview -> {out_html}")
            return int(ExitCode.OK)

        if args.cmd == "patch":
            src = _read_text(args.file)
            patch_doc = json.loads(_read_text(args.patch_file))
            prev = preview_patch(src, patch_doc, filename=str(args.file), entry=args.entry)
            if args.patch_cmd == "apply":
                tmp = args.file.with_suffix(args.file.suffix + ".tmp")
                tmp.write_text(prev.patched_source, encoding="utf-8")
                tmp.replace(args.file)
            _emit(
                prev.to_dict(),
                args.json,
                f"Patch {'applied' if args.patch_cmd == 'apply' else 'preview'} ({prev.base_revision} -> {prev.new_revision}):\n{prev.unified_diff}",
            )
            return int(ExitCode.OK)

        if args.cmd == "lsp":
            FormaLSPServer().serve_stdio()
            return int(ExitCode.OK)

        if args.cmd == "mcp":
            FormaMCPServer().serve_stdio()
            return int(ExitCode.OK)

        if args.cmd == "studio":
            if args.standalone_out:
                out = generate_standalone_studio_html(args.standalone_out)
                print(f"Generated FormaStudio v1.0.0 standalone workspace -> {out}")
                return int(ExitCode.OK)
            if not args.file:
                print("Specify a .forma file or --standalone-out <path.html>", file=sys.stderr)
                return int(ExitCode.PARSE_OR_TYPE_ERROR)
            serve_studio(args.file, entry=args.entry, port=args.port)
            return int(ExitCode.OK)

        if args.cmd == "bom":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            bom = generate_bom(rep)
            rendered = bom_to_csv(bom) if args.format == "csv" else json.dumps(bom, indent=2) + "\n"
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered, encoding="utf-8")
                print(f"Wrote BOM ({args.format.upper()}) -> {args.out} ({bom['part_count']} parts, {bom['totals']['mass_g']:.2f} g)")
            else:
                sys.stdout.write(rendered)
            return int(ExitCode.OK)

        if args.cmd == "check-interference":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            res = check_assembly_interference(rep, tolerance_mm=args.tolerance_mm)
            _emit(
                res,
                args.json,
                f"INTERFERENCE {res['status']}: {fir.model_name} "
                f"({res['pairs_checked']} pairs checked, {res['interfering_count']} interfering, min_clearance={res['min_clearance_mm']} mm)",
            )
            return int(ExitCode.OK if res["status"] == "PASS" else ExitCode.GEOMETRY_OR_VALIDATION_ERROR)

        if args.cmd == "metrology":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            met = compute_precision_metrology(rep)
            _emit(
                met,
                args.json,
                f"METROLOGY {fir.model_name}: mass={met['total_mass_g']:.2f} g, "
                f"CoM={met['center_of_mass_mm']} mm, backend={met['brep_backend']['mode']}",
            )
            return int(ExitCode.OK)

        if args.cmd == "solve-param":
            src = _read_text(args.file)
            sdk = FormaAgentSDK()
            res = sdk.solve_parameter_goal(
                src,
                parameter=args.param,
                metric=args.metric,
                target_value=args.target,
                min_val=args.min_val,
                max_val=args.max_val,
                unit=args.unit,
                filename=str(args.file),
                entry=args.entry,
            )
            if args.apply:
                tmp = args.file.with_suffix(args.file.suffix + ".tmp")
                tmp.write_text(res["patched_source"], encoding="utf-8")
                tmp.replace(args.file)
            out_payload = {k: v for k, v in res.items() if k != "patched_source"}
            _emit(
                out_payload,
                args.json,
                f"SOLVED {args.param}={res['solved_value']}{args.unit} -> {args.metric}={res['achieved_value']} "
                f"(target={args.target}, err={res['error']}, iters={res['iterations']})",
            )
            return int(ExitCode.OK)

        if args.cmd == "drawing":
            src = _read_text(args.file)
            fir = SemanticCompiler().compile_source(src, filename=str(args.file), entry=args.entry)
            rep = GeometryEvaluator().evaluate(fir)
            out_p = export_drawing_dxf(rep, args.out) if args.format == "dxf" else export_drawing_svg(rep, args.out)
            payload = {"status": "ok", "format": args.format, "output": str(out_p), "file_bytes": out_p.stat().st_size}
            _emit(payload, args.json, f"Exported {fir.model_name} 2D drawing ({args.format.upper()}) -> {out_p} ({out_p.stat().st_size} bytes)")
            return int(ExitCode.OK)

        if args.cmd == "agent-schema":
            print(json.dumps({"schema": "forma.agent.tools/1.0", "tools": export_agent_tool_schemas()}, indent=2))
            return int(ExitCode.OK)

        if args.cmd == "domain":
            from .domains import (
                build_bird,
                build_designer_armchair,
                build_fish,
                build_human_figure,
                build_quadruped_animal,
                build_sports_coupe,
            )
            from .eval import EvaluationReport
            from .geometry import compute_bounds
            from .rigging import export_rigged_glb

            builders = {
                "human": (build_human_figure, True),
                "animal": (build_quadruped_animal, True),
                "bird": (build_bird, True),
                "fish": (build_fish, True),
                "armchair": (build_designer_armchair, False),
                "coupe": (build_sports_coupe, False),
            }
            fn, is_rigged = builders[args.kind]
            built = fn()
            if is_rigged:
                export_rigged_glb(built, args.out)
                payload = {
                    "status": "ok",
                    "kind": args.kind,
                    "rigged": True,
                    "joints": len(built.joints),
                    "morph_targets": [m.name for m in built.morph_targets],
                    "triangles": int(len(built.mesh.indices)),
                    "output": str(args.out),
                }
            else:
                from .geometry import collect_meshes

                bmin, bmax = compute_bounds(built)
                parts = collect_meshes(built)
                dummy_fir = FIRDocument(
                    schema_version="forma.ir/0.1",
                    source_version="1.3.0",
                    model_name=built.name,
                    source_file="<domain>",
                    source_sha256="domain",
                    coordinate_frame={"handedness": "right", "up": "Z", "length_unit": "m"},
                    parameters={},
                    nodes=[],
                    output_node_id="",
                    output_node_name=built.name,
                    graph_hash="domain",
                )
                rep = EvaluationReport(
                    fir=dummy_fir,
                    output=built,
                    representation="Group",
                    bounds_min=bmin,
                    bounds_max=bmax,
                    volume_m3=0.0,
                    total_vertices=sum(len(m.vertices) for m in parts),
                    total_triangles=sum(len(m.indices) for m in parts),
                    node_count=len(parts),
                    cache_hits=0,
                    cache_misses=0,
                    elapsed_ms=0.0,
                )
                export_glb(rep, args.out, write_manifest=False)
                payload = {
                    "status": "ok",
                    "kind": args.kind,
                    "rigged": False,
                    "parts": len(built.children),
                    "output": str(args.out),
                }
            _emit(payload, args.json, f"Exported domain asset '{args.kind}' -> {args.out}")
            return int(ExitCode.OK)

        if args.cmd == "fmt":
            src = _read_text(args.file)
            formatted = format_document(parse_source(src, filename=str(args.file)))
            if args.write:
                args.file.write_text(formatted, encoding="utf-8")
                print(f"Formatted {args.file}")
            else:
                sys.stdout.write(formatted)
            return int(ExitCode.OK)

        return int(ExitCode.UNSUPPORTED_FORMAT_OR_BACKEND)
    except FormaError as exc:
        if getattr(args, "json", False):
            print(json.dumps({"status": "error", "diagnostic": exc.diagnostic.to_dict()}, indent=2))
        else:
            print(exc.diagnostic.format_human(), file=sys.stderr)
        return int(exc.exit_code)
    except OSError as exc:
        print(f"error[E5000]: I/O failure: {exc}", file=sys.stderr)
        return int(ExitCode.IO_OR_PERMISSION_ERROR)


if __name__ == "__main__":
    sys.exit(main())

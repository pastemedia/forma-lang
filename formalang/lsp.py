"""FormaLang v0.3 Language Server Protocol (LSP) over JSON-RPC 2.0 stdio (zero external dependencies)."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO, Dict, List, Optional

from .diagnostics import FormaError
from .sema import SemanticCompiler
from .syntax import format_document, parse_source

BUILTIN_DOCS: Dict[str, str] = {
    "box": "`box(x: length, y: length, z: length) -> MeshSolid`\nCentred axis-aligned box.",
    "sphere": "`sphere(r: length, segments: int, rings: int) -> MeshSolid`\nPolygonal sphere approximation.",
    "cylinder": "`cylinder(r: length, h: length, segments: int) -> MeshSolid`\nCentred cylinder along Z.",
    "polygon": "`polygon(points: List<Vec2>) -> Profile2D`\nClosed simple 2D contour in XY plane.",
    "rounded_rect": "`rounded_rect(w: length, d: length, radius: length[, segments: int]) -> Profile2D`\nCentred filleted rectangle profile.",
    "bezier_profile": "`bezier_profile(points: List<Vec2>[, segments: int]) -> Profile2D`\nSmooth closed cubic Bezier spline contour.",
    "fillet_profile": "`fillet_profile(profile: Profile2D, radius: length[, segments: int]) -> Profile2D`\nRounds every corner of a 2D profile with circular arcs.",
    "shell": "`shell(solid: MeshSolid, thickness: length) -> MeshSolid`\nHollows a solid into a closed thin-wall enclosure.",
    "svg_profile": "`svg_profile(path: string[, scale: length]) -> Profile2D`\nImports closed GSL/SVG contour.",
    "extrude": "`extrude(profile: Profile2D, h: length) -> MeshSolid`\nExtrudes profile from Z=0 to +h.",
    "revolve": "`revolve(profile: Profile2D, angle: angle, segments: int) -> MeshSolid`\nRevolves XZ profile around Z.",
    "sweep": "`sweep(profile: Profile2D, path: List<Vec3>) -> MeshSolid`\nParallel-transport sweep along 3D path.",
    "loft": "`loft(profiles: List<Profile2D>, heights: List<length>) -> MeshSolid`\nLofts profiles across Z heights.",
    "bevel": "`bevel(solid: MeshSolid, width: length) -> MeshSolid`\nChamfers edges of a supported box solid.",
    "subdivide": "`subdivide(solid: MeshSolid, levels: int) -> MeshSolid`\nLoop triangle subdivision (1 <= levels <= 3).",
    "twist": "`twist(solid: MeshSolid, total_angle: angle) -> MeshSolid`\nTwists solid smoothly around local Z.",
    "taper": "`taper(solid: MeshSolid, top_scale: scalar) -> MeshSolid`\nTapers X/Y cross-section from base to top.",
    "align_socket": "`align_socket(shape, from_pt: Vec3, to_pt: Vec3) -> same`\nSnaps shape from local socket `from_pt` onto target socket `to_pt`.",
    "move": "`move(shape, delta: Vec3) -> same`\nTranslates shape by (dx, dy, dz).",
    "rotate": "`rotate(shape, axis: Vec3, angle: angle) -> same`\nRotates shape around axis through origin.",
    "scale": "`scale(shape, factor: scalar | Vec3) -> same`\nScales shape (negative flips winding).",
    "mirror": "`mirror(shape, plane_normal: Vec3) -> same`\nMirrors shape across plane through origin.",
    "linear_array": "`linear_array(shape, count: int, step: Vec3) -> Group`\nBounded linear repeat (<= 1000).",
    "radial_array": "`radial_array(shape, count: int, axis: Vec3, angle: angle) -> Group`\nBounded circular repeat (<= 1000).",
    "group": "`group(shapes: List<Shape>) -> Group`\nAssembly preserving child identities and slots.",
    "union": "`union(a: MeshSolid, b: MeshSolid) -> MeshSolid`\nCSG Boolean union.",
    "difference": "`difference(a: MeshSolid, b: MeshSolid) -> MeshSolid`\nCSG Boolean difference (a - b).",
    "intersect": "`intersect(a: MeshSolid, b: MeshSolid) -> MeshSolid`\nCSG Boolean intersection.",
    "uv_unwrap": "`uv_unwrap(shape[, scale: length]) -> same`\nBox/triplanar TEXCOORD_0 UV projection.",
    "grain_uv": "`grain_uv(shape[, tile_size: length]) -> same`\nGrain-aligned box UV projection aligned to dominant part axis.",
    "simplify": "`simplify(mesh, ratio: scalar) -> Mesh`\nLOD vertex-clustering reduction with error bound.",
    "airfoil_wing": "`airfoil_wing(span: length, root_chord: length, tip_chord: length, sweep_back: length, dihedral: length) -> MeshSolid`\nSwept NACA 4-digit airfoil wing solid.",
    "feather_blade": "`feather_blade(length: length, width: length, thickness: length, camber: length) -> MeshSolid`\nCambered organic feather vane solid.",
    "fusiform": "`fusiform(length: length, max_width: length, max_height: length, stations: int) -> MeshSolid`\nStreamlined biological fusiform lofted body.",
    "fin_blade": "`fin_blade(base_length: length, height: length, thickness: length, sweep: length) -> MeshSolid`\nTapered aquatic dorsal/pectoral/caudal fin solid.",
    "human_figure": "`human_figure(height: length[, build: scalar, resolution: int]) -> Mesh`\nParametric anthropometric human figure mesh.",
    "quadruped_figure": "`quadruped_figure(body_length: length, hip_height: length[, resolution: int]) -> Mesh`\nParametric smooth-blended quadruped animal mesh.",
    "bird_figure": "`bird_figure(body_length: length, wing_span: length[, feather_count: int]) -> Mesh`\nStreamlined bird figure with airfoil wings and feather array.",
    "fish_figure": "`fish_figure(length: length, body_height: length) -> Mesh`\nStreamlined fusiform fish figure with fins and axial UVs.",
    "armchair": "`armchair(width: length, depth: length, height: length) -> Group`\nErgonomic designer armchair assembly with grain-aligned UVs.",
    "sports_coupe": "`sports_coupe(length: length, width: length, height: length) -> Group`\nAerodynamic sports coupe assembly with cabin and wheel groups.",
    "heightfield": "`heightfield(w, d, max_h, rows, cols, seed) -> MeshSolid`\nDeterministic seeded terrain tile.",
}

KEYWORDS = ["import", "as", "model", "param", "let", "shape", "require", "slot", "socket", "output", "true", "false"]
UNITS = ["mm", "cm", "m", "in", "ft", "mm2", "m2", "mm3", "m3", "deg", "rad", "%"]


def _word_at(text: str, line: int, character: int) -> str:
    lines = text.splitlines()
    if line < 0 or line >= len(lines):
        return ""
    row = lines[line]
    if not row:
        return ""
    pos = max(0, min(character, len(row) - 1))
    start = pos
    while start > 0 and (row[start - 1].isalnum() or row[start - 1] == "_"):
        start -= 1
    end = pos
    while end < len(row) and (row[end].isalnum() or row[end] == "_"):
        end += 1
    return row[start:end]


class FormaLSPServer:
    """Stateless-capable LSP handler usable over stdio or directly in tests."""

    def __init__(self) -> None:
        self.documents: Dict[str, str] = {}
        self.compiler = SemanticCompiler()
        self.shutdown_requested = False

    def analyze_diagnostics(self, uri: str, text: str) -> List[Dict[str, Any]]:
        filename = uri.replace("file://", "")
        try:
            self.compiler.compile_source(text, filename=filename)
            return []
        except FormaError as exc:
            diag = exc.diagnostic
            sp = diag.span
            sl = max(0, (sp.start_line - 1)) if sp else 0
            sc = max(0, (sp.start_col - 1)) if sp else 0
            el = max(sl, (sp.end_line - 1)) if sp else sl
            ec = max(sc + 1, (sp.end_col - 1)) if sp else sc + 1
            return [
                {
                    "range": {"start": {"line": sl, "character": sc}, "end": {"line": el, "character": ec}},
                    "severity": 1 if diag.severity == "error" else 2,
                    "code": diag.code,
                    "source": "formalang",
                    "message": diag.message + (f"\nHint: {diag.repair_hint}" if diag.repair_hint else ""),
                }
            ]

    def handle_message(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process one JSON-RPC message and return zero or more outgoing responses/notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        outgoing: List[Dict[str, Any]] = []

        if method == "initialize":
            outgoing.append(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "serverInfo": {"name": "forma-lsp", "version": "1.3.0"},
                        "capabilities": {
                            "textDocumentSync": 1,  # Full sync
                            "hoverProvider": True,
                            "completionProvider": {"triggerCharacters": [".", ":"]},
                            "documentFormattingProvider": True,
                        },
                    },
                }
            )
            return outgoing

        if method == "shutdown":
            self.shutdown_requested = True
            outgoing.append({"jsonrpc": "2.0", "id": req_id, "result": None})
            return outgoing

        if method == "textDocument/didOpen":
            td = params["textDocument"]
            uri, text = td["uri"], td["text"]
            self.documents[uri] = text
            outgoing.append(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {"uri": uri, "diagnostics": self.analyze_diagnostics(uri, text)},
                }
            )
            return outgoing

        if method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            changes = params.get("contentChanges", [])
            if changes:
                self.documents[uri] = changes[-1]["text"]
            outgoing.append(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {"uri": uri, "diagnostics": self.analyze_diagnostics(uri, self.documents.get(uri, ""))},
                }
            )
            return outgoing

        if method == "textDocument/hover":
            uri = params["textDocument"]["uri"]
            pos = params["position"]
            text = self.documents.get(uri, "")
            word = _word_at(text, pos["line"], pos["character"])
            if word in BUILTIN_DOCS:
                result: Any = {"contents": {"kind": "markdown", "value": BUILTIN_DOCS[word]}}
            else:
                # Try resolving declared parameter value
                result = None
                try:
                    fir = self.compiler.compile_source(text, filename=uri.replace("file://", ""))
                    if word in fir.parameters:
                        pm = fir.parameters[word]
                        result = {
                            "contents": {
                                "kind": "markdown",
                                "value": f"`param {word}: {pm['type']}` = `{pm['value']}` (canonical SI)",
                            }
                        }
                except FormaError:
                    pass
            outgoing.append({"jsonrpc": "2.0", "id": req_id, "result": result})
            return outgoing

        if method == "textDocument/completion":
            items = []
            for kw in KEYWORDS:
                items.append({"label": kw, "kind": 14})  # Keyword
            for fn, doc in BUILTIN_DOCS.items():
                items.append({"label": fn, "kind": 3, "documentation": doc})  # Function
            for u in UNITS:
                items.append({"label": u, "kind": 11})  # Unit
            outgoing.append({"jsonrpc": "2.0", "id": req_id, "result": {"isIncomplete": False, "items": items}})
            return outgoing

        if method == "textDocument/formatting":
            uri = params["textDocument"]["uri"]
            text = self.documents.get(uri, "")
            edits: List[Dict[str, Any]] = []
            try:
                formatted = format_document(parse_source(text, filename=uri.replace("file://", "")))
                lines = text.splitlines()
                edits.append(
                    {
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": len(lines) + 1, "character": 0},
                        },
                        "newText": formatted,
                    }
                )
            except FormaError:
                pass
            outgoing.append({"jsonrpc": "2.0", "id": req_id, "result": edits})
            return outgoing

        if req_id is not None:
            outgoing.append({"jsonrpc": "2.0", "id": req_id, "result": None})
        return outgoing

    def serve_stdio(self, rfile: Optional[BinaryIO] = None, wfile: Optional[BinaryIO] = None) -> None:
        inp = rfile or sys.stdin.buffer
        out = wfile or sys.stdout.buffer
        while True:
            headers: Dict[str, str] = {}
            while True:
                line = inp.readline()
                if not line:
                    return
                if line in (b"\r\n", b"\n"):
                    break
                k, _, v = line.decode("ascii", errors="ignore").partition(":")
                headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0"))
            if clen <= 0:
                continue
            body = inp.read(clen)
            msg = json.loads(body.decode("utf-8"))
            if msg.get("method") == "exit":
                return
            for resp in self.handle_message(msg):
                payload = json.dumps(resp).encode("utf-8")
                out.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
                out.flush()

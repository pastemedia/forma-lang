"""Section 14 Conformance, Acceptance, Security, and Property Test Suite for FormaLang v0.1."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from formalang import (
    ExitCode,
    GeometryBudget,
    GeometryError,
    GeometryEvaluator,
    IndexedMesh,
    ParseError,
    ResourceLimitError,
    SemanticCompiler,
    TypeAndSemaError,
    export_glb,
    export_obj,
    export_stl,
    format_document,
    parse_source,
    preview_patch,
    source_revision_id,
    validate_glb,
    validate_mesh,
)
from formalang.diagnostics import SecurityIOError
from formalang.geometry import csg_boolean, make_box


class FormaLangConformanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = SemanticCompiler()
        self.evaluator = GeometryEvaluator()

    # 1. 1m cube fixture
    def test_01_unit_cube(self) -> None:
        src = """@version 0.1;
model cube {
  shape c = box(1m, 1m, 1m);
  output c;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.total_triangles, 12)
        self.assertAlmostEqual(rep.volume_m3, 1.0, places=9)
        self.assertTrue(rep.topology.is_watertight)
        self.assertTrue(rep.topology.is_manifold)
        self.assertTrue(rep.topology.is_consistently_oriented)
        for i in range(3):
            self.assertAlmostEqual(rep.bounds_max[i] - rep.bounds_min[i], 1.0, places=9)

    # 2. Table example fixture (Section 4.2 & 14)
    def test_02_table_fixture(self) -> None:
        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        fir = self.compiler.compile_source(src, filename="table.forma")
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.representation, "Group")
        self.assertEqual(len(rep.part_reports), 5)  # slab + 4 legs
        self.assertAlmostEqual((rep.bounds_max[0] - rep.bounds_min[0]) * 1000.0, 1200.0, places=6)
        self.assertAlmostEqual((rep.bounds_max[1] - rep.bounds_min[1]) * 1000.0, 600.0, places=6)
        self.assertAlmostEqual(rep.bounds_min[2] * 1000.0, 0.0, places=6)  # all feet at Z=0
        self.assertAlmostEqual(rep.bounds_max[2] * 1000.0, 750.0, places=6)
        for part in rep.part_reports:
            self.assertEqual(part["material_slot"], "wood")

    # 3. Parametric table width edit via .formapatch.json (incremental cache + comment preservation + stale rev)
    def test_03_parametric_patch_and_incremental_cache(self) -> None:
        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        rev = source_revision_id(src)
        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": rev,
            "operations": [
                {"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": 1400, "unit": "mm"}}
            ],
        }
        ev = GeometryEvaluator()
        prev = preview_patch(src, patch_doc, filename="table.forma", evaluator=ev)
        # Comment preserved verbatim
        self.assertIn("// Section 4.2 canonical furniture example", prev.patched_source)
        # New width is 1400mm
        self.assertAlmostEqual((prev.after_report.bounds_max[0] - prev.after_report.bounds_min[0]) * 1000.0, 1400.0, places=6)
        # Incremental cache hit: leg_shape did not change so it was reused from cache!
        self.assertGreaterEqual(prev.after_report.cache_hits, 1)

        # Stale base_revision rejected
        stale_patch = dict(patch_doc, base_revision="sha256:0000000000000000")
        with self.assertRaises(TypeAndSemaError) as ctx:
            preview_patch(src, stale_patch, filename="table.forma")
        self.assertEqual(ctx.exception.diagnostic.code, "E2100")

    # 4. Cylinder 64 segments polygonal volume
    def test_04_cylinder_64_segments(self) -> None:
        src = """@version 0.1;
model cyl {
  shape c = cylinder(4mm, 10mm, 64);
  output c;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        expected_mm3 = (64 / 2.0) * (4.0 ** 2) * math.sin(2.0 * math.pi / 64.0) * 10.0
        self.assertTrue(rep.topology.is_watertight)
        self.assertTrue(rep.topology.is_consistently_oriented)
        self.assertAlmostEqual(rep.volume_m3 * 1e9, expected_mm3, places=4)

    # 5. Two-hole mounting plate Boolean CSG (Section 4.3 & 14)
    def test_05_two_hole_mounting_plate(self) -> None:
        src = (ROOT / "examples" / "mounting_plate.forma").read_text(encoding="utf-8")
        fir = self.compiler.compile_source(src, filename="mounting_plate.forma")
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.representation, "MeshSolid")
        self.assertTrue(rep.topology.is_watertight, f"Plate not watertight: {rep.topology}")
        self.assertTrue(rep.topology.is_manifold)
        self.assertTrue(rep.topology.is_consistently_oriented)
        # Exact polygonal net volume = 80*60*10 - 2 * (64/2)*4^2*sin(2pi/64)*10
        hole_poly_mm3 = (64 / 2.0) * (4.0 ** 2) * math.sin(2.0 * math.pi / 64.0) * 10.0
        expected_net_mm3 = 48000.0 - 2.0 * hole_poly_mm3
        measured_mm3 = rep.volume_m3 * 1e9
        self.assertAlmostEqual(measured_mm3, expected_net_mm3, delta=0.05)

    # 6. Disjoint intersection -> EmptySolid diagnostic
    def test_06_disjoint_intersection_diagnosed(self) -> None:
        src = """@version 0.1;
model empty_test {
  shape a = box(10mm, 10mm, 10mm);
  shape b = move(box(10mm, 10mm, 10mm), (50mm, 0mm, 0mm));
  shape c = intersect(a, b);
  output c;
}
"""
        fir = self.compiler.compile_source(src)
        with self.assertRaises(GeometryError) as ctx:
            self.evaluator.evaluate(fir)
        self.assertEqual(ctx.exception.diagnostic.code, "E3060")
        self.assertEqual(ctx.exception.exit_code, ExitCode.GEOMETRY_OR_VALIDATION_ERROR)

    # 7. Tangent / coplanar Boolean
    def test_07_coplanar_union(self) -> None:
        src = """@version 0.1;
model coplanar {
  shape a = box(20mm, 20mm, 10mm);
  shape b = move(box(20mm, 20mm, 10mm), (10mm, 0mm, 0mm));
  shape u = union(a, b);
  output u;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        # Union of two 20x20x10 boxes overlapping by 10mm -> 30x20x10 = 6000 mm3
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 6000.0, delta=0.1)

    # 8. Open / non-manifold mesh rejected for solid Boolean
    def test_08_open_mesh_rejected_as_solid(self) -> None:
        box_a = make_box(0.02, 0.02, 0.02)
        open_mesh = IndexedMesh(
            vertices=box_a.vertices.copy(),
            indices=box_a.indices[:-2].copy(),  # drop 1 face -> open boundary!
            face_slots=box_a.face_slots[:-2].copy(),
            representation="MeshSolid",
        )
        with self.assertRaises(GeometryError) as ctx:
            csg_boolean(box_a, open_mesh, "union", GeometryBudget())
        self.assertEqual(ctx.exception.diagnostic.code, "E3011")

    # 9. Mirrored / rotated mesh preserves positive outward volume & winding
    def test_09_mirrored_and_rotated_winding(self) -> None:
        src = """@version 0.1;
model xform {
  shape a = box(20mm, 10mm, 5mm);
  shape r = rotate(a, (0, 0, 1), 90deg);
  shape m = scale(r, (-1, 1, 1));
  output m;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        self.assertTrue(rep.topology.is_consistently_oriented)
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 1000.0, places=5)
        # Rotated 90deg around Z: X extent becomes 10mm, Y extent becomes 20mm
        self.assertAlmostEqual((rep.bounds_max[0] - rep.bounds_min[0]) * 1000.0, 10.0, places=5)
        self.assertAlmostEqual((rep.bounds_max[1] - rep.bounds_min[1]) * 1000.0, 20.0, places=5)

    # 10. Closed 2D profile extrusion vs self-intersecting profile rejection
    def test_10_profile_extrusion_and_self_intersection(self) -> None:
        src_ok = (ROOT / "examples" / "l_bracket.forma").read_text(encoding="utf-8")
        fir = self.compiler.compile_source(src_ok)
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        self.assertGreater(rep.volume_m3, 0.0)

        src_bad = """@version 0.1;
model bowtie {
  shape p = polygon([(0mm, 0mm), (10mm, 10mm), (10mm, 0mm), (0mm, 10mm)]);
  shape e = extrude(p, 5mm);
  output e;
}
"""
        fir_bad = self.compiler.compile_source(src_bad)
        with self.assertRaises(GeometryError) as ctx:
            self.evaluator.evaluate(fir_bad)
        self.assertEqual(ctx.exception.diagnostic.code, "E3033")

    # 11. Invalid dimension & dependency cycle diagnostics
    def test_11_invalid_dimension_and_cycle(self) -> None:
        bad_dim = """@version 0.1;
model bad {
  let x = 10mm + 5;
  shape b = box(10mm, 10mm, 10mm);
  output b;
}
"""
        with self.assertRaises(TypeAndSemaError) as ctx:
            self.compiler.compile_source(bad_dim)
        self.assertEqual(ctx.exception.diagnostic.code, "E2022")

        cycle_src = """@version 0.1;
model cyc {
  let a = b + 1mm;
  let b = a + 1mm;
  shape c = box(a, b, 10mm);
  output c;
}
"""
        with self.assertRaises(TypeAndSemaError) as ctx:
            self.compiler.compile_source(cycle_src)
        self.assertEqual(ctx.exception.diagnostic.code, "E2041")

    # 12. GLB export + independent validator + Z-up -> Y-up bounds + OBJ/STL
    def test_12_glb_manifest_and_exporters(self) -> None:
        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        fir = self.compiler.compile_source(src, filename="table.forma")
        rep = self.evaluator.evaluate(fir)
        with tempfile.TemporaryDirectory() as td:
            glb_path = Path(td) / "table.glb"
            out_glb, out_man = export_glb(rep, glb_path)
            self.assertTrue(out_glb.is_file())
            self.assertIsNotNone(out_man)
            val = validate_glb(out_glb)
            self.assertTrue(val["valid"], f"GLB validation errors: {val['errors']}")
            self.assertEqual(val["node_count"], 5)
            # In Y-up delivery frame: Y is height (0..0.75m), X is width (-0.6..0.6m), Z is depth (-0.3..0.3m)
            dmin = val["delivery_bounds_y_up_m"]["min"]
            dmax = val["delivery_bounds_y_up_m"]["max"]
            self.assertAlmostEqual(dmax[0] - dmin[0], 1.2, places=4)
            self.assertAlmostEqual(dmin[1], 0.0, places=4)
            self.assertAlmostEqual(dmax[1], 0.75, places=4)
            self.assertAlmostEqual(dmax[2] - dmin[2], 0.6, places=4)

            manifest = json.loads(out_man.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "omega.geometry.asset/0.1")
            self.assertEqual(len(manifest["nodes"]), 5)

            obj_p, obj_side = export_obj(rep, Path(td) / "table.obj")
            stl_p, stl_side = export_stl(rep, Path(td) / "table.stl")
            self.assertTrue(obj_p.is_file() and obj_side.is_file())
            self.assertTrue(stl_p.is_file() and stl_side.is_file())

    # 13. Unit equivalence (1000mm == 1m, 1in == 25.4mm)
    def test_13_unit_equivalence(self) -> None:
        src = """@version 0.1;
model units {
  require 1000mm == 1m;
  require 1in == 25.4mm;
  require 1ft == 12in;
  require 180deg == 3.141592653589793rad;
  shape b = box(1in, 25.4mm, 0.0254m);
  output b;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertAlmostEqual(rep.volume_m3, 0.0254 ** 3, places=10)

    # 14. Security: path traversal import rejection & resource limit cap
    def test_14_security_and_resource_budget(self) -> None:
        traversal = """@version 0.1;
import "../etc/passwd" as bad;
model m {
  shape b = box(1m, 1m, 1m);
  output b;
}
"""
        with self.assertRaises(SecurityIOError) as ctx:
            self.compiler.compile_source(traversal)
        self.assertEqual(ctx.exception.exit_code, ExitCode.IO_OR_PERMISSION_ERROR)

        # Triangle budget enforcement
        src = """@version 0.1;
model big {
  shape s = sphere(1m, 64, 32);
  output s;
}
"""
        fir = self.compiler.compile_source(src)
        tiny_budget = GeometryBudget(max_triangles=50)
        with self.assertRaises(ResourceLimitError) as ctx2:
            GeometryEvaluator(budget=tiny_budget).evaluate(fir)
        self.assertEqual(ctx2.exception.exit_code, ExitCode.CANCELLED_OR_RESOURCE_LIMIT)

    # 15. Property test: rigid motion preserves volume & canonical FIR hash determinism
    def test_15_rigid_motion_and_determinism(self) -> None:
        src = """@version 0.1;
model rigid {
  shape b = box(30mm, 20mm, 15mm);
  shape t = move(rotate(b, (1, 1, 1), 47deg), (120mm, -45mm, 80mm));
  output t;
}
"""
        fir1 = self.compiler.compile_source(src)
        fir2 = self.compiler.compile_source(src)
        self.assertEqual(fir1.graph_hash, fir2.graph_hash)
        rep = self.evaluator.evaluate(fir1)
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 30.0 * 20.0 * 15.0, places=5)

    # 16. Formatter round-trip & CLI end-to-end
    def test_16_formatter_and_cli_e2e(self) -> None:
        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        formatted = format_document(parse_source(src))
        fir_orig = self.compiler.compile_source(src)
        fir_fmt = self.compiler.compile_source(formatted)
        self.assertEqual(fir_orig.graph_hash, fir_fmt.graph_hash)

        # Run CLI check & export via subprocess
        res = subprocess.run(
            [sys.executable, "-m", "formalang", "check", str(ROOT / "examples" / "mounting_plate.forma"), "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["model_name"], "mounting_plate")
        self.assertTrue(data["topology"]["is_watertight"])



    # --- FormaLang v0.2 Conformance Tests ---

    def test_17_revolve_bottle_uv_and_sockets(self) -> None:
        p = ROOT / "examples" / "bottle.forma"
        src = p.read_text(encoding="utf-8")
        fir = self.compiler.compile_source(src, filename=str(p))
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight, f"Bottle not watertight: {rep.topology}")
        self.assertTrue(rep.topology.is_consistently_oriented)
        self.assertAlmostEqual((rep.bounds_max[2] - rep.bounds_min[2]) * 1000.0, 225.0, places=4)
        self.assertIn("cap_mount", fir.sockets)
        with tempfile.TemporaryDirectory() as td:
            glb_p, man_p = export_glb(rep, Path(td) / "bottle.glb")
            val = validate_glb(glb_p)
            self.assertTrue(val["valid"], msg=val["errors"])
            self.assertTrue(val["has_uvs"])
            manifest = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertIn("cap_mount", manifest["sockets_delivery_y_up_m"])

    def test_18_flange_csg_and_radial_array(self) -> None:
        p = ROOT / "examples" / "flange.forma"
        fir = self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p))
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.representation, "Group")
        self.assertEqual(len(rep.part_reports), 7)  # 1 flanged pipe + 6 bolts
        for part in rep.part_reports:
            self.assertTrue(part["topology"]["is_watertight"], msg=part)
        self.assertIn("pipe_inlet", fir.sockets)
        self.assertIn("pipe_outlet", fir.sockets)

    def test_19_cross_file_import_bevel_loft_mirror(self) -> None:
        p = ROOT / "examples" / "desk_assembly.forma"
        fir = self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p))
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.representation, "Group")
        self.assertEqual(len(rep.part_reports), 5)  # beveled top + 4 lofted/mirrored legs
        for part in rep.part_reports:
            self.assertTrue(part["topology"]["is_watertight"], msg=part)
            self.assertTrue(part["topology"]["is_consistently_oriented"], msg=part)
            self.assertGreater(part["topology"]["signed_volume_m3"], 0.0)
        self.assertAlmostEqual((rep.bounds_max[0] - rep.bounds_min[0]) * 1000.0, 1400.0, places=4)
        self.assertAlmostEqual((rep.bounds_max[1] - rep.bounds_min[1]) * 1000.0, 700.0, places=4)
        self.assertAlmostEqual((rep.bounds_max[2] - rep.bounds_min[2]) * 1000.0, 750.0, places=4)

    def test_20_sweep_parallel_transport(self) -> None:
        src = """@version 0.2;
model elbow {
  shape prof = polygon([(-5mm, -5mm), (5mm, -5mm), (5mm, 5mm), (-5mm, 5mm)]);
  shape tube = sweep(prof, [(0mm, 0mm, 0mm), (0mm, 0mm, 40mm), (30mm, 0mm, 70mm), (70mm, 0mm, 70mm)]);
  output tube;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        self.assertTrue(rep.topology.is_consistently_oriented)
        self.assertGreater(rep.volume_m3, 0.0)

    def test_21_linear_array_and_bounds_cap(self) -> None:
        src = """@version 0.2;
model slats {
  shape s = box(10mm, 100mm, 5mm);
  shape arr = linear_array(s, 5, (20mm, 0mm, 0mm));
  output arr;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(len(rep.part_reports), 5)
        self.assertAlmostEqual((rep.bounds_max[0] - rep.bounds_min[0]) * 1000.0, 90.0, places=4)

        bad_src = """@version 0.2;
model huge {
  shape s = box(1mm, 1mm, 1mm);
  shape arr = linear_array(s, 5000, (2mm, 0mm, 0mm));
  output arr;
}
"""
        with self.assertRaises(ResourceLimitError):
            self.compiler.compile_source(bad_src)

    def test_22_svg_gsl_profile_extrusion(self) -> None:
        p = ROOT / "examples" / "signage_badge.forma"
        fir = self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p))
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        self.assertTrue(rep.topology.is_consistently_oriented)
        self.assertAlmostEqual((rep.bounds_max[2] - rep.bounds_min[2]) * 1000.0, 12.0, places=4)

    def test_23_heightfield_determinism_and_watertight(self) -> None:
        p = ROOT / "examples" / "terrain_tile.forma"
        src = p.read_text(encoding="utf-8")
        fir1 = self.compiler.compile_source(src, filename=str(p))
        fir2 = self.compiler.compile_source(src, filename=str(p))
        self.assertEqual(fir1.graph_hash, fir2.graph_hash)
        rep1 = self.evaluator.evaluate(fir1)
        rep2 = GeometryEvaluator().evaluate(fir2)
        self.assertTrue(rep1.topology.is_watertight)
        self.assertAlmostEqual(rep1.volume_m3, rep2.volume_m3, places=10)

    def test_24_simplify_lod_reduction(self) -> None:
        src = """@version 0.2;
model lod_test {
  shape hi = sphere(100mm, 32, 16);
  shape lo = simplify(hi, 0.25);
  output lo;
}
"""
        fir = self.compiler.compile_source(src)
        rep = self.evaluator.evaluate(fir)
        self.assertEqual(rep.representation, "Mesh")
        self.assertLess(rep.total_triangles, 32 * 16 * 2)
        self.assertIsNotNone(rep.part_reports[0]["lod_error_m"])

    def test_25_bevel_oversize_error(self) -> None:
        src = """@version 0.2;
model bad_bevel {
  shape b = box(10mm, 10mm, 10mm);
  shape c = bevel(b, 6mm);
  output c;
}
"""
        fir = self.compiler.compile_source(src)
        with self.assertRaises(GeometryError) as ctx:
            self.evaluator.evaluate(fir)
        self.assertEqual(ctx.exception.diagnostic.code, "E3132")

    def test_26_formapack_bundle_and_security_guards(self) -> None:
        import zipfile
        from formalang import pack_formapack, verify_formapack

        p = ROOT / "examples" / "bottle.forma"
        fir = self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p))
        rep = self.evaluator.evaluate(fir)
        with tempfile.TemporaryDirectory() as td:
            pack_p = pack_formapack(p, rep, Path(td) / "bottle.formapack")
            res = verify_formapack(pack_p)
            self.assertTrue(res["valid"])
            self.assertEqual(res["model_name"], "bottle")

            # Malicious traversal archive rejected
            evil_p = Path(td) / "evil.formapack"
            with zipfile.ZipFile(evil_p, "w") as zf:
                zf.writestr("../escape.txt", "bad")
            with self.assertRaises(SecurityIOError) as ctx:
                verify_formapack(evil_p)
            self.assertEqual(ctx.exception.diagnostic.code, "E5022")

    # --- FormaLang v0.3 Conformance Tests ---

    def test_27_lsp_initialize_diagnostics_hover_completion_format(self) -> None:
        from formalang.lsp import FormaLSPServer

        srv = FormaLSPServer()
        init_res = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})[0]
        self.assertEqual(init_res["result"]["serverInfo"]["name"], "forma-lsp")

        # Valid document -> 0 diagnostics
        good = "@version 0.3;\nmodel m { param w: length = 50mm; shape b = box(w, w, w); output b; }\n"
        out_ok = srv.handle_message({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": {"textDocument": {"uri": "file:///test.forma", "text": good}},
        })[0]
        self.assertEqual(out_ok["params"]["diagnostics"], [])

        # Hover on built-in 'box' and declared param 'w'
        box_col = good.splitlines()[1].index("box")
        hov_box = srv.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": {"textDocument": {"uri": "file:///test.forma"}, "position": {"line": 1, "character": box_col}},
        })[0]
        self.assertIn("box(", hov_box["result"]["contents"]["value"])

        # Invalid unit -> diagnostic with exact error code
        bad = "@version 0.3;\nmodel m { let x = 10mm + 5; shape b = box(10mm, 10mm, 10mm); output b; }\n"
        out_err = srv.handle_message({
            "jsonrpc": "2.0", "method": "textDocument/didChange",
            "params": {"textDocument": {"uri": "file:///test.forma"}, "contentChanges": [{"text": bad}]},
        })[0]
        self.assertEqual(len(out_err["params"]["diagnostics"]), 1)
        self.assertEqual(out_err["params"]["diagnostics"][0]["code"], "E2022")

        # Completion & Formatting
        comp = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "textDocument/completion", "params": {}})[0]
        labels = {i["label"] for i in comp["result"]["items"]}
        self.assertIn("revolve", labels)
        self.assertIn("subdivide", labels)

        srv.documents["file:///test.forma"] = good
        fmt = srv.handle_message({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/formatting",
            "params": {"textDocument": {"uri": "file:///test.forma"}},
        })[0]
        self.assertEqual(len(fmt["result"]), 1)
        self.assertIn("output b;", fmt["result"][0]["newText"])

    def test_28_subdivide_loop_and_budget_cap(self) -> None:
        src = "@version 0.3;\nmodel s { shape b = subdivide(box(10mm, 10mm, 10mm), 1); output b; }\n"
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertEqual(rep.total_triangles, 48)
        self.assertTrue(rep.topology.is_watertight)
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 1000.0, places=5)

        # Preflight 4^L budget guard
        src_hi = "@version 0.3;\nmodel s { shape b = subdivide(box(10mm, 10mm, 10mm), 3); output b; }\n"
        with self.assertRaises(ResourceLimitError):
            GeometryEvaluator(budget=GeometryBudget(max_triangles=200)).evaluate(self.compiler.compile_source(src_hi))

    def test_29_twist_and_taper_modifiers(self) -> None:
        src = "@version 0.3;\nmodel frustum { shape b = taper(box(20mm, 20mm, 30mm), 0.5); output b; }\n"
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertTrue(rep.topology.is_watertight)
        # Exact frustum volume = h/3 * (A1 + A2 + sqrt(A1*A2)) = 30/3 * (400 + 100 + 200) = 7000 mm3
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 7000.0, places=4)

        vase_p = ROOT / "examples" / "sculpted_vase.forma"
        rep_v = self.evaluator.evaluate(self.compiler.compile_source(vase_p.read_text(encoding="utf-8"), filename=str(vase_p)))
        self.assertTrue(rep_v.topology.is_watertight)
        self.assertGreater(rep_v.total_triangles, 100)

    def test_30_studio_server_live_patch_and_undo(self) -> None:
        from formalang.studio import FormaStudioSession

        orig_text = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "table.forma"
            tf.write_text(orig_text, encoding="utf-8")
            sess = FormaStudioSession(tf)
            rev0 = sess.current_revision
            s1 = sess.apply_parameter_edit("width", 1500, "mm", persist=True)
            self.assertAlmostEqual((s1["bounds_max"][0] - s1["bounds_min"][0]) * 1000.0, 1500.0, places=4)
            self.assertIn("// Section 4.2 canonical furniture example", s1["source"])
            self.assertTrue(s1["can_undo"])

            s_undo = sess.undo(persist=True)
            self.assertEqual(s_undo["revision"], rev0)
            self.assertEqual(tf.read_text(encoding="utf-8"), orig_text)
            self.assertTrue(s_undo["can_redo"])

    def test_31_archlang_component_pilot(self) -> None:
        from formalang.arch_bridge import instantiate_arch_component

        desk_p = ROOT / "examples" / "desk_assembly.forma"
        res = instantiate_arch_component(
            desk_p,
            length_params_mm={"width": 1600.0, "depth": 800.0, "height": 760.0},
            bim_class="IfcFurniture",
        )
        contract = res.to_contract_dict()
        self.assertEqual(contract["schema"], "omega.arch.component/0.3")
        self.assertEqual(contract["bim_class"], "IfcFurniture")
        self.assertTrue(contract["watertight_all_parts"])
        self.assertAlmostEqual(contract["dimensions_m"][0], 1.6, places=5)
        self.assertAlmostEqual(contract["dimensions_m"][1], 0.8, places=5)
        self.assertAlmostEqual(contract["dimensions_m"][2], 0.76, places=5)
        self.assertAlmostEqual(contract["sockets_m"]["work_surface"][2], 0.76, places=5)

    def test_32_ai_patch_token_economy_and_roundtrip(self) -> None:
        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": source_revision_id(src),
            "operations": [{"op": "set_parameter", "model": "table", "parameter": "height", "value": {"number": 800, "unit": "mm"}}],
        }
        compact = json.dumps(patch_doc, separators=(",", ":"))
        # Terse single-parameter AI patch stays compact (<= 185 chars ≈ < 45 tokens)
        self.assertLessEqual(len(compact), 185)
        prev = preview_patch(src, patch_doc)
        self.assertAlmostEqual(prev.after_report.bounds_max[2] * 1000.0, 800.0, places=5)

    def test_33_cli_v03_check_and_export(self) -> None:
        res = subprocess.run(
            [sys.executable, "-m", "formalang", "check", str(ROOT / "examples" / "sculpted_vase.forma"), "--json"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["model_name"], "sculpted_vase")
        self.assertTrue(data["topology"]["is_watertight"])

    def test_34_studio_standalone_html_generation(self) -> None:
        from formalang.studio import generate_standalone_studio_html

        with tempfile.TemporaryDirectory() as td:
            out = generate_standalone_studio_html(Path(td) / "studio.html")
            html = out.read_text(encoding="utf-8")
            self.assertIn("FormaStudio v1.3.0", html)
            self.assertIn("forma.patch/0.1", html)
            self.assertNotIn("https://", html)  # 100% offline, zero external CDNs


    # --- FormaLang v0.4 Conformance Tests ---

    def test_35_rounded_rect_and_fillet_profile_exact_area(self) -> None:
        src = (
            "@version 0.4;\n"
            "model rr {\n"
            "  shape p = rounded_rect(100mm, 60mm, 10mm, 16);\n"
            "  shape s = extrude(p, 20mm);\n"
            "  output s;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertTrue(rep.topology.is_watertight)
        # Analytic volume = (w*d - (4 - pi)*r^2) * h
        expected_mm3 = (100.0 * 60.0 - (4.0 - math.pi) * 100.0) * 20.0
        self.assertAlmostEqual(rep.volume_m3 * 1e9, expected_mm3, delta=60.0)

        # Fillet on arbitrary polygon
        src_f = (
            "@version 0.4;\n"
            "model fp {\n"
            "  shape base = polygon([(-20mm, -15mm), (20mm, -15mm), (20mm, 15mm), (-20mm, 15mm)]);\n"
            "  shape rounded = fillet_profile(base, 5mm, 8);\n"
            "  shape s = extrude(rounded, 10mm);\n"
            "  output s;\n"
            "}\n"
        )
        rep_f = self.evaluator.evaluate(self.compiler.compile_source(src_f))
        self.assertTrue(rep_f.topology.is_watertight)
        expected_f = (40.0 * 30.0 - (4.0 - math.pi) * 25.0) * 10.0
        self.assertAlmostEqual(rep_f.volume_m3 * 1e9, expected_f, delta=30.0)

    def test_36_bezier_profile_smooth_extrude(self) -> None:
        src = (
            "@version 0.4;\n"
            "model bz {\n"
            "  shape p = bezier_profile([(0mm, -20mm), (25mm, -10mm), (18mm, 20mm), (-18mm, 20mm), (-25mm, -10mm)], 10);\n"
            "  shape s = extrude(p, 15mm);\n"
            "  output s;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertTrue(rep.topology.is_watertight)
        self.assertGreater(rep.total_triangles, 100)
        self.assertGreater(rep.volume_m3 * 1e9, 10000.0)

    def test_37_shell_hollow_enclosure_volume(self) -> None:
        src = (
            "@version 0.4;\n"
            "model hollow {\n"
            "  shape outer = box(40mm, 40mm, 40mm);\n"
            "  shape thin = shell(outer, 4mm);\n"
            "  output thin;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertTrue(rep.topology.is_watertight)
        # Outer 40^3 = 64000 mm3, inner (40-8)^3 = 32^3 = 32768 mm3 -> shell = 31232 mm3
        self.assertAlmostEqual(rep.volume_m3 * 1e9, 64000.0 - 32768.0, places=2)

    def test_38_step_ap214_export_and_structural_validation(self) -> None:
        from formalang.export import export_step, validate_step

        src = "@version 0.4;\nmodel cube { shape b = box(20mm, 20mm, 20mm); output b; }\n"
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "cube.step"
            export_step(rep, sp)
            val = validate_step(sp)
            self.assertTrue(val["valid"], msg=val["errors"])
            self.assertEqual(val["solid_count"], 1)
            self.assertEqual(val["shell_count"], 1)
            self.assertEqual(val["face_count"], 12)
            self.assertEqual(val["vertex_count"], 8)

    def test_39_cli_step_export_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            step_p = Path(td) / "table.step"
            r1 = subprocess.run(
                [sys.executable, "-m", "formalang", "export", str(ROOT / "examples" / "table.forma"), "--format", "step", "--out", str(step_p)],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            r2 = subprocess.run(
                [sys.executable, "-m", "formalang", "validate", str(step_p), "--json"],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            data = json.loads(r2.stdout)
            self.assertTrue(data["valid"])
            self.assertEqual(data["solid_count"], 5)
            self.assertEqual(data["face_count"], 60)

    def test_40_precision_enclosure_example_e2e(self) -> None:
        from formalang.export import export_glb, export_step, validate_glb, validate_step

        enc_p = ROOT / "examples" / "precision_enclosure.forma"
        fir = self.compiler.compile_source(enc_p.read_text(encoding="utf-8"), filename=str(enc_p))
        rep = self.evaluator.evaluate(fir)
        self.assertTrue(rep.topology.is_watertight)
        self.assertIn("pcb_mount", fir.sockets)
        self.assertIn("usb_port_center", fir.sockets)
        with tempfile.TemporaryDirectory() as td:
            glb_p, _ = export_glb(rep, Path(td) / "enc.glb")
            step_p = export_step(rep, Path(td) / "enc.step")
            v_glb = validate_glb(glb_p)
            v_step = validate_step(step_p)
            self.assertTrue(v_glb["valid"], msg=v_glb["errors"])
            self.assertTrue(v_glb["has_uvs"])
            self.assertTrue(v_step["valid"], msg=v_step["errors"])

    def test_41_vscode_extension_and_vsix_manifest(self) -> None:
        import zipfile as zf_mod
        from editors.vscode.build_vsix import build_vsix

        ext_dir = ROOT / "editors" / "vscode"
        pkg = json.loads((ext_dir / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["version"], "1.3.0")
        grammar = json.loads((ext_dir / "syntaxes" / "formalang.tmLanguage.json").read_text(encoding="utf-8"))
        self.assertEqual(grammar["scopeName"], "source.formalang")
        with tempfile.TemporaryDirectory() as td:
            vsix = build_vsix(ext_dir, Path(td) / "formalang.vsix")
            with zf_mod.ZipFile(vsix, "r") as z:
                names = set(z.namelist())
                self.assertIn("[Content_Types].xml", names)
                self.assertIn("extension.vsixmanifest", names)
                self.assertIn("extension/package.json", names)
                self.assertIn("extension/extension.js", names)

    def test_42_studio_v04_standalone_and_orthographic_views(self) -> None:
        from formalang.studio import generate_standalone_studio_html

        with tempfile.TemporaryDirectory() as td:
            out = generate_standalone_studio_html(Path(td) / "studio_v04.html")
            html = out.read_text(encoding="utf-8")
            self.assertIn("FormaStudio v1.3.0", html)
            self.assertIn("Side (+X)", html)
            self.assertIn("--format step", html)
            self.assertNotIn("https://", html)


    # --- FormaLang v0.5 Conformance Tests ---

    def test_43_align_socket_parametric_mating(self) -> None:
        src = (
            "@version 0.5;\n"
            "model stack {\n"
            "  param h1: length = 20mm;\n"
            "  param h2: length = 10mm;\n"
            "  shape base = move(box(40mm, 40mm, h1), (0mm, 0mm, h1 / 2));\n"
            "  shape cap_raw = box(30mm, 30mm, h2);\n"
            "  shape cap = align_socket(cap_raw, (0mm, 0mm, -h2 / 2), (0mm, 0mm, h1));\n"
            "  shape asm = group([base, cap]);\n"
            "  output asm;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        self.assertAlmostEqual(rep.bounds_min[2] * 1000.0, 0.0, places=5)
        self.assertAlmostEqual(rep.bounds_max[2] * 1000.0, 30.0, places=5)

    def test_44_bom_json_and_csv_mass_calculation(self) -> None:
        from formalang.bom import bom_to_csv, generate_bom

        src = (
            "@version 0.5;\n"
            "model block {\n"
            "  shape b = box(100mm, 100mm, 10mm);\n"
            '  slot b = "aluminum";\n'
            "  output b;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        bom = generate_bom(rep)
        self.assertEqual(bom["schema"], "forma.bom/0.5")
        self.assertEqual(bom["part_count"], 1)
        # 100*100*10 mm3 = 100 cm3 * 2.70 g/cm3 = 270.0 g
        self.assertAlmostEqual(bom["totals"]["volume_cm3"], 100.0, places=3)
        self.assertAlmostEqual(bom["totals"]["mass_g"], 270.0, places=2)
        csv_text = bom_to_csv(bom)
        self.assertIn("material_slot", csv_text)
        self.assertIn("aluminum", csv_text)

    def test_45_assembly_interference_pass_and_detect_collision(self) -> None:
        from formalang.bom import check_assembly_interference

        # Clean touching stack -> PASS
        ok_src = (
            "@version 0.5;\n"
            "model clean {\n"
            "  shape a = box(20mm, 20mm, 20mm);\n"
            "  shape b = move(box(20mm, 20mm, 20mm), (0mm, 0mm, 20mm));\n"
            "  shape g = group([a, b]);\n"
            "  output g;\n"
            "}\n"
        )
        res_ok = check_assembly_interference(self.evaluator.evaluate(self.compiler.compile_source(ok_src)))
        self.assertEqual(res_ok["status"], "PASS")
        self.assertEqual(res_ok["interfering_count"], 0)

        # Overlapping by 5mm -> INTERFERENCE
        bad_src = (
            "@version 0.5;\n"
            "model collide {\n"
            "  shape a = box(20mm, 20mm, 20mm);\n"
            "  shape b = move(box(20mm, 20mm, 20mm), (0mm, 0mm, 15mm));\n"
            "  shape g = group([a, b]);\n"
            "  output g;\n"
            "}\n"
        )
        res_bad = check_assembly_interference(self.evaluator.evaluate(self.compiler.compile_source(bad_src)))
        self.assertEqual(res_bad["status"], "INTERFERENCE")
        self.assertEqual(res_bad["interfering_count"], 1)
        self.assertAlmostEqual(res_bad["interfering_pairs"][0]["penetration_mm"], 5.0, places=3)

    def test_46_modular_enclosure_assembly_e2e_glb_step_bom(self) -> None:
        from formalang.bom import check_assembly_interference, generate_bom
        from formalang.export import export_glb, export_step, validate_glb, validate_step

        p = ROOT / "examples" / "modular_enclosure_assembly.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p)))
        bom = generate_bom(rep)
        self.assertEqual(bom["part_count"], 4)
        self.assertTrue(bom["all_watertight"])
        self.assertGreater(bom["totals"]["mass_g"], 200.0)
        inter = check_assembly_interference(rep)
        self.assertEqual(inter["status"], "PASS", msg=inter)
        with tempfile.TemporaryDirectory() as td:
            glb_p, _ = export_glb(rep, Path(td) / "mod.glb")
            step_p = export_step(rep, Path(td) / "mod.step")
            self.assertTrue(validate_glb(glb_p)["valid"])
            val_s = validate_step(step_p)
            self.assertTrue(val_s["valid"], msg=val_s["errors"])
            self.assertEqual(val_s["solid_count"], 4)

    def test_47_cli_bom_and_check_interference(self) -> None:
        p = str(ROOT / "examples" / "modular_enclosure_assembly.forma")
        r_bom = subprocess.run(
            [sys.executable, "-m", "formalang", "bom", p, "--format", "json"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bom.returncode, 0, msg=r_bom.stderr)
        bom = json.loads(r_bom.stdout)
        self.assertEqual(bom["part_count"], 4)

        r_int = subprocess.run(
            [sys.executable, "-m", "formalang", "check-interference", p, "--json"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_int.returncode, 0, msg=r_int.stderr)
        inter = json.loads(r_int.stdout)
        self.assertEqual(inter["status"], "PASS")

    def test_48_lsp_v05_align_socket_completion_and_hover(self) -> None:
        from formalang.lsp import FormaLSPServer

        srv = FormaLSPServer()
        comp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "textDocument/completion", "params": {}})[0]
        labels = {i["label"] for i in comp["result"]["items"]}
        self.assertIn("align_socket", labels)
        self.assertIn("rounded_rect", labels)
        self.assertIn("shell", labels)

    def test_49_release_kit_spec_changelog_license_ci(self) -> None:
        self.assertTrue((ROOT / "spec" / "FORMALANG_SPEC_v0.5.md").is_file())
        self.assertTrue((ROOT / "CHANGELOG.md").is_file())
        self.assertTrue((ROOT / "LICENSE").is_file())
        self.assertTrue((ROOT / ".github" / "workflows" / "ci.yml").is_file())
        self.assertIn("FormaLang Language Specification v0.5.0", (ROOT / "spec" / "FORMALANG_SPEC_v0.5.md").read_text(encoding="utf-8"))

    def test_50_v05_benchmarks_regression_gate(self) -> None:
        import time

        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        t0 = time.perf_counter()
        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": source_revision_id(src),
            "operations": [{"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": 1350, "unit": "mm"}}],
        }
        prev = preview_patch(src, patch_doc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 300.0)
        self.assertAlmostEqual((prev.after_report.bounds_max[0] - prev.after_report.bounds_min[0]) * 1000.0, 1350.0, places=4)


    # --- FormaLang v1.0.0 Conformance Tests ---

    def test_51_ai_sdk_inspect_and_verified_patch_rollback(self) -> None:
        from formalang.ai_sdk import FormaAgentSDK

        sdk = FormaAgentSDK()
        src = (ROOT / "examples" / "modular_enclosure_assembly.forma").read_text(encoding="utf-8")
        info = sdk.inspect_source(src)
        self.assertEqual(info["schema"], "forma.agent.inspect/1.0")
        self.assertTrue(info["all_watertight"])
        self.assertEqual(info["interference_status"], "PASS")

        # Valid patch -> ok=True
        ok_patch = {
            "schema": "forma.patch/0.1",
            "base_revision": info["revision"],
            "operations": [{"op": "set_parameter", "model": "modular_enclosure_assembly", "parameter": "base_h", "value": {"number": 40, "unit": "mm"}}],
        }
        res_ok = sdk.apply_verified_patch(src, ok_patch)
        self.assertTrue(res_ok.ok, msg=res_ok.error)
        self.assertEqual(res_ok.interference_status, "PASS")

        # Violating require base_h > 12mm -> transactional rollback (ok=False, repair_hint present)
        bad_patch = {
            "schema": "forma.patch/0.1",
            "base_revision": info["revision"],
            "operations": [{"op": "set_parameter", "model": "modular_enclosure_assembly", "parameter": "base_h", "value": {"number": 5, "unit": "mm"}}],
        }
        res_bad = sdk.apply_verified_patch(src, bad_patch)
        self.assertFalse(res_bad.ok)
        self.assertIsNone(res_bad.patched_source)
        self.assertIn("rolled back", res_bad.repair_hint or "")

    def test_52_ai_sdk_goal_seek_exact_mass_and_volume(self) -> None:
        from formalang.ai_sdk import FormaAgentSDK

        sdk = FormaAgentSDK()
        src = (
            "@version 1.0;\n"
            "model ingot {\n"
            "  param h: length = 10mm;\n"
            "  shape b = box(100mm, 100mm, h);\n"
            '  slot b = "aluminum";\n'
            "  output b;\n"
            "}\n"
        )
        # 100*100*h mm3 * 2.7 g/cm3 = 27 * h (mm) grams -> target 540g => h = 20.0 mm
        sol = sdk.solve_parameter_goal(src, parameter="h", metric="mass_g", target_value=540.0, min_val=5.0, max_val=50.0)
        self.assertTrue(sol["converged"])
        self.assertAlmostEqual(sol["solved_value"], 20.0, places=2)
        self.assertAlmostEqual(sol["achieved_value"], 540.0, places=1)

    def test_53_ai_sdk_tool_schemas_valid_json_schema(self) -> None:
        from formalang.ai_sdk import export_agent_tool_schemas

        schemas = export_agent_tool_schemas()
        names = {s["name"] for s in schemas}
        self.assertEqual(names, {"forma_inspect", "forma_patch", "forma_solve_param", "forma_export"})
        for s in schemas:
            self.assertEqual(s["parameters"]["type"], "object")

    def test_54_brep_metrology_centre_of_mass_and_inertia_tensor(self) -> None:
        from formalang.brep_adapter import compute_precision_metrology

        # 20x40x60 mm aluminum box centred at (0,0,0):
        # mass = 48 cm3 * 2.7 g/cm3 = 129.6 g
        # Ixx = m/12 * (dy^2 + dz^2) = 129.6/12 * (1600 + 3600) = 56160 g*mm^2
        # Iyy = m/12 * (dx^2 + dz^2) = 129.6/12 * (400 + 3600) = 43200 g*mm^2
        # Izz = m/12 * (dx^2 + dy^2) = 129.6/12 * (400 + 1600) = 21600 g*mm^2
        src = (
            "@version 1.0;\n"
            "model inertia_box {\n"
            "  shape b = box(20mm, 40mm, 60mm);\n"
            '  slot b = "aluminum";\n'
            "  output b;\n"
            "}\n"
        )
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        met = compute_precision_metrology(rep)
        self.assertEqual(met["schema"], "forma.metrology/1.0")
        self.assertAlmostEqual(met["total_mass_g"], 129.6, places=2)
        for c in met["center_of_mass_mm"]:
            self.assertAlmostEqual(c, 0.0, places=4)
        self.assertAlmostEqual(met["inertia_tensor_g_mm2"][0][0], 56160.0, places=1)
        self.assertAlmostEqual(met["inertia_tensor_g_mm2"][1][1], 43200.0, places=1)
        self.assertAlmostEqual(met["inertia_tensor_g_mm2"][2][2], 21600.0, places=1)

    def test_55_brep_analytic_vs_tessellation_error_report(self) -> None:
        from formalang.brep_adapter import compute_precision_metrology

        src = "@version 1.0;\nmodel cyl { shape c = cylinder(10mm, 25mm, 64); output c; }\n"
        rep = self.evaluator.evaluate(self.compiler.compile_source(src))
        met = compute_precision_metrology(rep)
        self.assertEqual(len(met["tessellation_audit"]), 1)
        aud = met["tessellation_audit"][0]
        self.assertEqual(aud["operation"], "cylinder")
        self.assertLess(aud["volume_error_pct"], 0.2)
        self.assertLess(aud["max_chord_error_mm"], 0.02)

    def test_56_cli_metrology_and_agent_schema(self) -> None:
        p = str(ROOT / "examples" / "modular_enclosure_assembly.forma")
        r1 = subprocess.run([sys.executable, "-m", "formalang", "metrology", p, "--json"], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        met = json.loads(r1.stdout)
        self.assertEqual(met["schema"], "forma.metrology/1.0")
        self.assertGreater(met["total_mass_g"], 300.0)

        r2 = subprocess.run([sys.executable, "-m", "formalang", "agent-schema"], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(r2.returncode, 0, msg=r2.stderr)
        sch = json.loads(r2.stdout)
        self.assertEqual(sch["schema"], "forma.agent.tools/1.0")
        self.assertEqual(len(sch["tools"]), 4)

    def test_57_cli_solve_param_e2e(self) -> None:
        p = str(ROOT / "examples" / "modular_enclosure_assembly.forma")
        r = subprocess.run(
            [
                sys.executable, "-m", "formalang", "solve-param", p,
                "--param", "base_h", "--metric", "mass_g", "--target", "350",
                "--min", "15", "--max", "80", "--json",
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        sol = json.loads(r.stdout)
        self.assertTrue(sol["converged"])
        self.assertAlmostEqual(sol["achieved_value"], 350.0, delta=0.5)

    def test_58_version_1_0_backward_compatibility(self) -> None:
        for ver in ("0.1", "0.2", "0.3", "0.4", "0.5", "1.0", "1.0.0"):
            src = f"@version {ver};\nmodel m {{ shape b = box(10mm, 10mm, 10mm); output b; }}\n"
            rep = self.evaluator.evaluate(self.compiler.compile_source(src))
            self.assertAlmostEqual(rep.volume_m3 * 1e9, 1000.0, places=5)

    def test_59_studio_v1_0_standalone_mass_and_offline_check(self) -> None:
        from formalang.studio import generate_standalone_studio_html

        with tempfile.TemporaryDirectory() as td:
            out = generate_standalone_studio_html(Path(td) / "studio_v1_0.html")
            html = out.read_text(encoding="utf-8")
            self.assertIn("FormaStudio v1.3.0", html)
            self.assertIn("m-mass", html)
            self.assertIn("solve-param", html)
            self.assertNotIn("https://", html)

    def test_60_v1_0_spec_and_package_completeness(self) -> None:
        import formalang
        self.assertEqual(formalang.__version__, "1.3.0")
        self.assertTrue((ROOT / "spec" / "FORMALANG_SPEC_v1.0.md").is_file())
        self.assertTrue((ROOT / "spec" / "FORMALANG_SPEC_v1.3.md").is_file())
        self.assertTrue((ROOT / "editors" / "vscode" / "formalang-vscode-1.3.0.vsix").is_file())


    # --- FormaLang v1.1.0 Conformance Tests ---

    def test_61_mcp_initialize_and_tools_list(self) -> None:
        from formalang.mcp_server import FormaMCPServer

        srv = FormaMCPServer()
        init = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init)
        self.assertEqual(init["result"]["serverInfo"]["name"], "forma-mcp")
        self.assertEqual(init["result"]["serverInfo"]["version"], "1.3.0")

        tl = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tl["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "forma_inspect",
                "forma_patch",
                "forma_solve_param",
                "forma_bom",
                "forma_metrology",
                "forma_check_interference",
                "forma_export",
                "forma_drawing",
                "forma_domain",
                "forma_lod",
                "forma_uv_check",
            },
        )

    def test_62_mcp_tools_call_inspect_bom_metrology(self) -> None:
        from formalang.mcp_server import FormaMCPServer

        srv = FormaMCPServer()
        f = str(ROOT / "examples" / "modular_enclosure_assembly.forma")
        r1 = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "forma_inspect", "arguments": {"file": f}}})
        self.assertFalse(r1["result"]["isError"])
        self.assertEqual(r1["result"]["structuredContent"]["interference_status"], "PASS")

        r2 = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "forma_metrology", "arguments": {"file": f}}})
        self.assertFalse(r2["result"]["isError"])
        self.assertGreater(r2["result"]["structuredContent"]["total_mass_g"], 300.0)

    def test_63_mcp_tools_call_solve_param_and_verified_patch(self) -> None:
        from formalang.mcp_server import FormaMCPServer

        srv = FormaMCPServer()
        f = str(ROOT / "examples" / "modular_enclosure_assembly.forma")
        r_sol = srv.handle_message({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "forma_solve_param",
                "arguments": {"file": f, "parameter": "base_h", "metric": "mass_g", "target_value": 340.0, "min_val": 15.0, "max_val": 80.0},
            },
        })
        self.assertFalse(r_sol["result"]["isError"])
        sol = r_sol["result"]["structuredContent"]
        self.assertTrue(sol["converged"])

        r_pat = srv.handle_message({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "forma_patch", "arguments": {"file": f, "patch": sol["patch"], "write": False}},
        })
        self.assertFalse(r_pat["result"]["isError"])
        self.assertTrue(r_pat["result"]["structuredContent"]["ok"])

    def test_64_stdlib_fasteners_bolt_and_washer(self) -> None:
        p = ROOT / "stdlib" / "fasteners.forma"
        src = p.read_text(encoding="utf-8")
        rep_b = self.evaluator.evaluate(self.compiler.compile_source(src, filename=str(p), entry="hex_bolt"))
        self.assertTrue(rep_b.topology.is_watertight)
        rep_w = self.evaluator.evaluate(self.compiler.compile_source(src, filename=str(p), entry="washer"))
        self.assertTrue(rep_w.topology.is_watertight)

    def test_65_stdlib_spur_gear_parametric_teeth(self) -> None:
        p = ROOT / "stdlib" / "gears.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p), entry="spur_gear"))
        self.assertEqual(len(rep.part_reports), 13)  # 1 hub + 12 teeth
        self.assertTrue(all(pr["topology"]["is_watertight"] for pr in rep.part_reports))

    def test_66_stdlib_gusset_bracket_watertight(self) -> None:
        p = ROOT / "stdlib" / "brackets.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p), entry="gusset_bracket"))
        self.assertTrue(rep.topology.is_watertight)
        self.assertGreater(rep.volume_m3 * 1e9, 5000.0)

    def test_67_gearbox_subassembly_stdlib_import_and_interference(self) -> None:
        from formalang.bom import generate_bom
        from formalang.export import export_glb, export_step, validate_glb, validate_step

        p = ROOT / "examples" / "gearbox_subassembly.forma"
        fir = self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p))
        rep = self.evaluator.evaluate(fir)
        bom = generate_bom(rep)
        self.assertTrue(bom["all_watertight"])
        # 11 parts (pinion) + 17 parts (driven) + 2 washers = 30 watertight parts
        self.assertEqual(bom["part_count"], 30)
        with tempfile.TemporaryDirectory() as td:
            glb_p, _ = export_glb(rep, Path(td) / "gearbox.glb")
            step_p = export_step(rep, Path(td) / "gearbox.step")
            self.assertTrue(validate_glb(glb_p)["valid"])
            val_s = validate_step(step_p)
            self.assertTrue(val_s["valid"], msg=val_s["errors"])
            self.assertEqual(val_s["solid_count"], 30)

    def test_68_cli_mcp_stdio_roundtrip(self) -> None:
        req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}) + "\n"
        r = subprocess.run(
            [sys.executable, "-m", "formalang", "mcp"],
            input=req, cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        resp = json.loads(r.stdout.strip())
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"], {})


    # --- FormaLang v1.2.0 Conformance Tests ---

    def test_69_orthographic_svg_drawing_views_dimensions_titleblock(self) -> None:
        from formalang.drawing import export_drawing_svg

        p = ROOT / "examples" / "precision_enclosure.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p)))
        with tempfile.TemporaryDirectory() as td:
            svg_p = export_drawing_svg(rep, Path(td) / "enc.svg")
            svg = svg_p.read_text(encoding="utf-8")
            self.assertIn('id="view-top"', svg)
            self.assertIn('id="view-front"', svg)
            self.assertIn('id="view-right"', svg)
            self.assertIn('id="view-iso"', svg)
            self.assertIn('id="title-block"', svg)
            self.assertIn("120.00 mm", svg)
            self.assertIn("precision_enclosure", svg)

    def test_70_dxf_r12_export_and_structural_validation(self) -> None:
        from formalang.drawing import export_drawing_dxf, validate_dxf

        p = ROOT / "examples" / "table.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p)))
        with tempfile.TemporaryDirectory() as td:
            dxf_p = export_drawing_dxf(rep, Path(td) / "table.dxf")
            val = validate_dxf(dxf_p)
            self.assertTrue(val["valid"], msg=val["errors"])
            self.assertEqual(val["layers"], ["FRONT", "RIGHT", "TOP"])
            self.assertGreater(val["line_count"], 50)

    def test_71_cli_drawing_svg_and_dxf(self) -> None:
        src_p = str(ROOT / "examples" / "precision_enclosure.forma")
        with tempfile.TemporaryDirectory() as td:
            svg_p = Path(td) / "enc.svg"
            dxf_p = Path(td) / "enc.dxf"
            r1 = subprocess.run([sys.executable, "-m", "formalang", "drawing", src_p, "--format", "svg", "--out", str(svg_p)], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertTrue(svg_p.is_file())
            r2 = subprocess.run([sys.executable, "-m", "formalang", "drawing", src_p, "--format", "dxf", "--out", str(dxf_p)], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            r3 = subprocess.run([sys.executable, "-m", "formalang", "validate", str(dxf_p), "--json"], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r3.returncode, 0, msg=r3.stderr)
            self.assertTrue(json.loads(r3.stdout)["valid"])

    def test_72_mcp_forma_drawing_tool(self) -> None:
        from formalang.mcp_server import FormaMCPServer

        with tempfile.TemporaryDirectory() as td:
            srv = FormaMCPServer(allowed_roots=[ROOT, Path(td)])
            out_svg = str(Path(td) / "mcp_out.svg")
            resp = srv.handle_message({
                "jsonrpc": "2.0", "id": 10, "method": "tools/call",
                "params": {"name": "forma_drawing", "arguments": {"file": str(ROOT / "examples" / "table.forma"), "format": "svg", "out": out_svg}},
            })
            # Verify sandbox rejects path outside allowed roots
            bad_srv = FormaMCPServer(allowed_roots=[ROOT])
            bad_resp = bad_srv.handle_message({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": {"name": "forma_drawing", "arguments": {"file": str(ROOT / "examples" / "table.forma"), "format": "svg", "out": out_svg}},
            })
            self.assertTrue(bad_resp["result"]["isError"])
            self.assertIn("E5022", bad_resp["result"]["content"][0]["text"])
            self.assertFalse(resp["result"]["isError"])
            self.assertTrue(Path(out_svg).is_file())

    def test_73_stdlib_ball_bearing_parametric(self) -> None:
        p = ROOT / "stdlib" / "bearings.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p), entry="ball_bearing"))
        self.assertEqual(len(rep.part_reports), 10)  # outer race + inner race + 8 balls
        self.assertTrue(all(pr["topology"]["is_watertight"] for pr in rep.part_reports))

    def test_74_stdlib_tslot_2020_extrusion(self) -> None:
        p = ROOT / "stdlib" / "extrusions.forma"
        rep = self.evaluator.evaluate(self.compiler.compile_source(p.read_text(encoding="utf-8"), filename=str(p), entry="tslot_2020"))
        self.assertTrue(rep.topology.is_watertight)
        self.assertAlmostEqual((rep.bounds_max[0] - rep.bounds_min[0]) * 1000.0, 20.0, places=4)
        self.assertAlmostEqual((rep.bounds_max[1] - rep.bounds_min[1]) * 1000.0, 20.0, places=4)
        self.assertAlmostEqual((rep.bounds_max[2] - rep.bounds_min[2]) * 1000.0, 200.0, places=4)

    def test_75_v1_2_version_and_vsix_completeness(self) -> None:
        import formalang
        self.assertEqual(formalang.__version__, "1.3.0")
        self.assertTrue((ROOT / "stdlib" / "bearings.forma").is_file())
        self.assertTrue((ROOT / "stdlib" / "extrusions.forma").is_file())


    def test_76_model_gallery_all_6_models_watertight_glb_step(self) -> None:
        from formalang.bom import generate_bom
        from formalang.export import export_glb, validate_glb

        gallery = sorted((ROOT / "examples" / "gallery").glob("*.forma"))
        self.assertEqual(len(gallery), 6)
        with tempfile.TemporaryDirectory() as td:
            for f in gallery:
                rep = self.evaluator.evaluate(self.compiler.compile_source(f.read_text(encoding="utf-8"), filename=str(f)))
                bom = generate_bom(rep)
                self.assertTrue(bom["all_watertight"], msg=f"{f.name} not watertight")
                glb_p, _ = export_glb(rep, Path(td) / f"{f.stem}.glb")
                self.assertTrue(validate_glb(glb_p)["valid"], msg=f"{f.name} GLB invalid")

    def test_77_furniture_collection_all_8_models_watertight_glb_step(self) -> None:
        from formalang.bom import generate_bom
        from formalang.export import export_glb, export_step, validate_glb, validate_step

        furn = sorted((ROOT / "examples" / "furniture").glob("*.forma"))
        self.assertEqual(len(furn), 8)
        with tempfile.TemporaryDirectory() as td:
            for f in furn:
                rep = self.evaluator.evaluate(self.compiler.compile_source(f.read_text(encoding="utf-8"), filename=str(f)))
                bom = generate_bom(rep)
                self.assertTrue(bom["all_watertight"], msg=f"{f.name} not watertight")
                glb_p, _ = export_glb(rep, Path(td) / f"{f.stem}.glb")
                self.assertTrue(validate_glb(glb_p)["valid"], msg=f"{f.name} GLB invalid")
                step_p = export_step(rep, Path(td) / f"{f.stem}.step")
                self.assertTrue(validate_step(step_p)["valid"], msg=f"{f.name} STEP invalid")

    def test_78_manifold_csg_backend_and_fallback(self) -> None:
        import os
        from formalang.geometry import detect_csg_backend, validate_mesh

        plate_src = (ROOT / "examples" / "mounting_plate.forma").read_text(encoding="utf-8")
        old_env = os.environ.get("FORMA_CSG_BACKEND")
        try:
            os.environ["FORMA_CSG_BACKEND"] = "manifold"
            info_m = detect_csg_backend()
            self.assertEqual(info_m["backend"], "manifold3d")
            rep_m = self.evaluator.evaluate(self.compiler.compile_source(plate_src, filename="mounting_plate.forma"))
            topo_m = validate_mesh(rep_m.output)
            self.assertTrue(topo_m.is_watertight)

            os.environ["FORMA_CSG_BACKEND"] = "omega_bsp"
            info_b = detect_csg_backend()
            self.assertEqual(info_b["backend"], "omega_bsp_cpp")
            rep_b = self.evaluator.evaluate(self.compiler.compile_source(plate_src, filename="mounting_plate.forma"))
            topo_b = validate_mesh(rep_b.output)
            self.assertTrue(topo_b.is_watertight)

            # Both CSG backends agree closely on net solid volume
            self.assertAlmostEqual(topo_m.signed_volume, topo_b.signed_volume, delta=1e-7)
        finally:
            if old_env is None:
                os.environ.pop("FORMA_CSG_BACKEND", None)
            else:
                os.environ["FORMA_CSG_BACKEND"] = old_env

    def test_79_narrowphase_interference_no_false_positive(self) -> None:
        from formalang.bom import check_assembly_interference

        # L-shaped solid with a smaller cube nestled cleanly inside its empty concave corner:
        # AABBs overlap strongly, but exact solids do not intersect at all.
        src = """@version 1.2;
model l_fit {
  shape a = move(box(100mm, 20mm, 20mm), (50mm, 10mm, 10mm));
  shape b = move(box(20mm, 80mm, 20mm), (10mm, 60mm, 10mm));
  shape l_shape = union(a, b);
  shape filler = move(box(40mm, 40mm, 20mm), (50mm, 50mm, 10mm));
  shape asm = group([l_shape, filler]);
  output asm;
}
"""
        rep = self.evaluator.evaluate(self.compiler.compile_source(src, filename="l_fit.forma"))
        res = check_assembly_interference(rep)
        self.assertEqual(res["check_method"], "narrowphase_manifold")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["interfering_count"], 0)

    def test_80_occt_adapter_and_metrology_metadata(self) -> None:
        from formalang.brep_adapter import compute_precision_metrology, occt_export_analytic_step

        src = (ROOT / "examples" / "modular_enclosure_assembly.forma").read_text(encoding="utf-8")
        rep = self.evaluator.evaluate(self.compiler.compile_source(src, filename="modular_enclosure_assembly.forma"))
        met = compute_precision_metrology(rep)
        self.assertIn("csg_backend", met)
        self.assertEqual(met["csg_backend"]["backend"], "manifold3d")
        self.assertIn("brep_backend", met)
        self.assertIn("all_valid_solids", met)
        self.assertTrue(met["all_valid_solids"])
        self.assertIn("warnings", met)
        with tempfile.TemporaryDirectory() as td:
            out_step = Path(td) / "analytic.step"
            occt_res = occt_export_analytic_step(rep, out_step)
            if not met["brep_backend"]["available"]:
                self.assertIsNone(occt_res)
            else:
                self.assertEqual(occt_res, out_step)
                self.assertTrue(out_step.is_file())

    def test_81_patch_overlap_and_nonfinite_rejection(self) -> None:
        from formalang.diagnostics import ParseError, TypeAndSemaError
        from formalang.patch import preview_patch, source_revision_id

        src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
        rev = source_revision_id(src)

        overlap_patch = {
            "schema": "forma.patch/0.1",
            "base_revision": rev,
            "operations": [
                {"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": 1300, "unit": "mm"}},
                {"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": 1400, "unit": "mm"}},
            ],
        }
        with self.assertRaises(TypeAndSemaError) as ctx_ov:
            preview_patch(src, overlap_patch, filename="table.forma")
        self.assertEqual(ctx_ov.exception.diagnostic.code, "E2104")

        nan_patch = {
            "schema": "forma.patch/0.1",
            "base_revision": rev,
            "operations": [
                {"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": float("nan"), "unit": "mm"}},
            ],
        }
        with self.assertRaises(ParseError) as ctx_nan:
            preview_patch(src, nan_patch, filename="table.forma")
        self.assertEqual(ctx_nan.exception.diagnostic.code, "E1050")

    def test_82_mcp_parse_error_and_symlink_rejection(self) -> None:
        import io
        from formalang.mcp_server import FormaMCPServer

        inp = io.StringIO("{not valid json\n")
        out = io.StringIO()
        srv = FormaMCPServer(allowed_roots=[ROOT])
        srv.serve_stdio(inp=inp, out=out)
        resp = json.loads(out.getvalue().strip())
        self.assertEqual(resp["error"]["code"], -32700)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            link_p = td_p / "link.forma"
            link_p.symlink_to(ROOT / "examples" / "table.forma")
            srv_td = FormaMCPServer(allowed_roots=[td_p])
            r_sym = srv_td.handle_message({
                "jsonrpc": "2.0", "id": 99, "method": "tools/call",
                "params": {"name": "forma_inspect", "arguments": {"file": str(link_p)}},
            })
            self.assertTrue(r_sym["result"]["isError"])
            self.assertIn("E5022", r_sym["result"]["content"][0]["text"])

    def test_83_studio_post_validation_and_ui_serving(self) -> None:
        import http.client
        import threading
        from formalang.studio import create_studio_server

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "table.forma"
            fp.write_text((ROOT / "examples" / "table.forma").read_text(encoding="utf-8"), encoding="utf-8")
            srv = create_studio_server(fp, port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                # GET / serves real interactive Studio HTML (not a stub)
                conn.request("GET", "/")
                r_ui = conn.getresponse()
                body_ui = r_ui.read().decode("utf-8")
                self.assertEqual(r_ui.status, 200)
                self.assertIn("<!DOCTYPE html>", body_ui)
                self.assertIn("canvas", body_ui)

                # Malformed JSON -> 400
                conn.request("POST", "/api/patch", body=b"{bad json", headers={"Content-Type": "application/json"})
                r_bad = conn.getresponse()
                r_bad.read()
                self.assertEqual(r_bad.status, 400)

                # Missing required fields -> 400
                conn.request("POST", "/api/patch", body=b'{"parameter":"width"}', headers={"Content-Type": "application/json"})
                r_miss = conn.getresponse()
                r_miss.read()
                self.assertEqual(r_miss.status, 400)

                # Oversized Content-Length -> 413
                conn.request("POST", "/api/patch", body=b"", headers={"Content-Length": str(2 * 1024 * 1024)})
                r_big = conn.getresponse()
                r_big.read()
                self.assertEqual(r_big.status, 413)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_84_metrology_open_and_inward_mesh_warnings(self) -> None:
        from formalang.brep_adapter import compute_mesh_mass_properties
        from formalang.geometry import make_box

        box = make_box(1.0, 1.0, 1.0)
        # Flip winding to inward-facing
        inward = type(box)(
            vertices=box.vertices.copy(),
            indices=box.indices[:, [0, 2, 1]].copy(),
            face_slots=box.face_slots.copy(),
            slot_names=list(box.slot_names),
            representation="MeshSolid",
        )
        mp_in = compute_mesh_mass_properties(inward, 1000.0)
        self.assertFalse(mp_in["valid_solid"])
        self.assertTrue(any("negative" in w.lower() for w in mp_in["warnings"]))

        # Drop one face -> open mesh
        open_mesh = type(box)(
            vertices=box.vertices.copy(),
            indices=box.indices[:-1].copy(),
            face_slots=box.face_slots[:-1].copy(),
            slot_names=list(box.slot_names),
            representation="Mesh",
        )
        mp_open = compute_mesh_mass_properties(open_mesh, 1000.0)
        self.assertFalse(mp_open["valid_solid"])
        self.assertTrue(any("watertight" in w.lower() for w in mp_open["warnings"]))

    def test_85_native_cpp_nonfinite_and_budget_errors(self) -> None:
        import ctypes
        from formalang.geometry import _NATIVE_LIB, make_box

        self.assertIsNotNone(_NATIVE_LIB)
        a = make_box(1.0, 1.0, 1.0)
        va = np.ascontiguousarray(a.vertices, dtype=np.float64)
        ia = np.ascontiguousarray(a.indices, dtype=np.uint32)
        sa = np.ascontiguousarray(a.face_slots, dtype=np.int32)

        # NaN vertex coordinate -> status -2
        va_nan = va.copy()
        va_nan[0, 0] = float("nan")
        ptr_nan = _NATIVE_LIB.omega_csg_op(
            va_nan.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), va_nan.shape[0],
            ia.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ia.shape[0],
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), va.shape[0],
            ia.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ia.shape[0],
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            0, 10000,
        )
        try:
            self.assertEqual(ptr_nan.contents.status, -2)
        finally:
            _NATIVE_LIB.omega_mesh_free(ptr_nan)

        # Tiny max_triangles budget -> status -3
        ptr_bud = _NATIVE_LIB.omega_csg_op(
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), va.shape[0],
            ia.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ia.shape[0],
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), va.shape[0],
            ia.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ia.shape[0],
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            0, 2,
        )
        try:
            self.assertEqual(ptr_bud.contents.status, -3)
        finally:
            _NATIVE_LIB.omega_mesh_free(ptr_bud)

    def test_86_sdf_implicit_mt6_watertight_and_budget(self) -> None:
        import math
        from formalang.diagnostics import ResourceLimitError
        from formalang.geometry import validate_mesh
        from formalang.implicit import (
            extract_sdf_mesh,
            sdf_capsule,
            sdf_mirror_x,
            sdf_smooth_union,
            sdf_sphere,
        )

        # Sphere accuracy & watertightness
        s = sdf_sphere((0.0, 0.0, 0.0), 0.1)
        ms = extract_sdf_mesh(s, resolution=20)
        ts = validate_mesh(ms)
        self.assertTrue(ts.is_watertight and ts.is_manifold and ts.is_consistently_oriented)
        exact = (4.0 / 3.0) * math.pi * (0.1 ** 3)
        self.assertAlmostEqual(ts.signed_volume, exact, delta=exact * 0.02)

        # Smooth-blended organic bilateral form
        limb = sdf_capsule((0.05, 0.0, 0.0), (0.14, 0.0, -0.08), 0.03, 0.015)
        body = sdf_smooth_union(sdf_sphere((0.0, 0.0, 0.0), 0.07), sdf_mirror_x(limb), k=0.025)
        mb = extract_sdf_mesh(body, resolution=20)
        tb = validate_mesh(mb)
        self.assertTrue(tb.is_watertight and tb.is_manifold and tb.is_consistently_oriented)
        self.assertGreater(tb.signed_volume, 0.0)

        # Strict voxel budget enforcement
        with self.assertRaises(ResourceLimitError) as ctx:
            extract_sdf_mesh(s, resolution=40, max_voxels=1000)
        self.assertEqual(ctx.exception.diagnostic.code, "E6020")

    def test_87_surface_rmf_sweep_airfoil_feather_fin(self) -> None:
        import math
        from formalang.geometry import validate_mesh
        from formalang.surface import (
            make_feather_blade,
            make_fin_blade,
            make_fusiform_loft,
            make_swept_wing,
            rmf_sweep_profile,
        )

        pts = [[0.0, t * 0.4, 0.08 * math.sin(t * math.pi * 2.0)] for t in np.linspace(0.0, 1.0, 12)]
        prof = [[0.03 * math.cos(a), 0.03 * math.sin(a)] for a in np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)]
        for m in (
            rmf_sweep_profile(prof, pts),
            make_swept_wing(side=1),
            make_swept_wing(side=-1),
            make_feather_blade(),
            make_fusiform_loft(),
            make_fin_blade(),
        ):
            t = validate_mesh(m)
            self.assertTrue(t.is_watertight and t.is_manifold and t.is_consistently_oriented, msg=m.name)
            self.assertGreater(t.signed_volume, 0.0, msg=m.name)
            self.assertIsNotNone(m.corner_uvs, msg=m.name)

    def test_88_rigging_gltf_skins_and_morph_targets(self) -> None:
        import struct
        from formalang.domains import build_fish
        from formalang.export import validate_glb
        from formalang.rigging import export_rigged_glb

        fish = build_fish()
        wsum = np.sum(fish.skin_weights, axis=1)
        self.assertTrue(np.allclose(wsum, 1.0, atol=1e-5))
        self.assertEqual(len(fish.morph_targets), 2)

        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "salmon.glb"
            export_rigged_glb(fish, out_glb)
            self.assertTrue(validate_glb(out_glb)["valid"])
            raw = out_glb.read_bytes()
            json_len = struct.unpack_from("<I", raw, 12)[0]
            gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
            self.assertEqual(len(gltf["skins"]), 1)
            self.assertEqual(len(gltf["skins"][0]["joints"]), 6)
            prim = gltf["meshes"][0]["primitives"][0]
            self.assertIn("JOINTS_0", prim["attributes"])
            self.assertIn("WEIGHTS_0", prim["attributes"])
            self.assertEqual(len(prim["targets"]), 2)
            self.assertEqual(gltf["meshes"][0]["extras"]["targetNames"], ["swim_left", "swim_right"])

    def test_89_grain_aligned_uvs_and_lod_chain(self) -> None:
        from formalang.geometry import make_sphere
        from formalang.uv_lod import build_lod_chain, unwrap_grain_aligned_box_uvs, uv_diagnostics

        sph = make_sphere(0.25, segments=20, rings=14)
        uv_sph = unwrap_grain_aligned_box_uvs(sph, grain_axis="auto", tile_size_m=0.5)
        diag = uv_diagnostics(uv_sph)
        self.assertTrue(diag["has_uvs"] and diag["all_finite"])
        self.assertGreater(diag["uv_span"][0], 0.5)

        lods = build_lod_chain(uv_sph, ratios=(1.0, 0.5, 0.25))
        self.assertEqual(len(lods), 3)
        self.assertGreaterEqual(lods[0]["triangles"], lods[1]["triangles"])
        self.assertGreaterEqual(lods[1]["triangles"], lods[2]["triangles"])
        self.assertEqual(lods[0]["error_bound_m"], 0.0)

    def test_90_all_6_domain_builders_watertight_uv_glb(self) -> None:
        from formalang.domains import (
            build_bird,
            build_designer_armchair,
            build_fish,
            build_human_figure,
            build_quadruped_animal,
            build_sports_coupe,
        )
        from formalang.export import validate_glb
        from formalang.geometry import collect_meshes, validate_mesh
        from formalang.rigging import export_rigged_glb

        with tempfile.TemporaryDirectory() as td:
            for fn in (build_human_figure, build_quadruped_animal, build_bird, build_fish):
                asset = fn()
                t = validate_mesh(asset.mesh)
                self.assertTrue(t.is_watertight and t.is_manifold and t.is_consistently_oriented, msg=asset.name)
                self.assertIsNotNone(asset.mesh.corner_uvs, msg=asset.name)
                out = Path(td) / f"{asset.name}.glb"
                export_rigged_glb(asset, out)
                self.assertTrue(validate_glb(out)["valid"], msg=asset.name)

            for fn in (build_designer_armchair, build_sports_coupe):
                grp = fn()
                ms = collect_meshes(grp)
                self.assertGreater(len(ms), 0)
                for m in ms:
                    t = validate_mesh(m)
                    self.assertTrue(t.is_watertight and t.is_manifold and t.is_consistently_oriented, msg=m.name)
                    self.assertIsNotNone(m.corner_uvs, msg=m.name)

    def test_91_cli_domain_export_glb(self) -> None:
        from formalang.export import validate_glb

        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "fish_cli.glb"
            proc = subprocess.run(
                [sys.executable, "-m", "formalang", "domain", "fish", "--out", str(out_glb), "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(proc.stdout)
            self.assertTrue(data["rigged"])
            self.assertEqual(data["joints"], 6)
            self.assertTrue(validate_glb(out_glb)["valid"])

    def test_92_analytical_sdf_normals_and_kine_v1_1(self) -> None:
        import struct
        from formalang.domains import build_human_figure, build_quadruped_animal
        from formalang.rigging import export_rigged_glb

        with tempfile.TemporaryDirectory() as td:
            for fn in (build_human_figure, build_quadruped_animal):
                asset = fn()
                self.assertIsNotNone(asset.vertex_normals)
                self.assertEqual(asset.vertex_normals.shape, asset.mesh.vertices.shape)
                self.assertEqual(asset.skinning_mode, "dqs")
                out = Path(td) / f"{asset.name}.glb"
                export_rigged_glb(asset, out)
                raw = out.read_bytes()
                jlen = struct.unpack_from("<I", raw, 12)[0]
                gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
                self.assertEqual(gltf["asset"]["extras"]["kine_contract"], "omega.kine.rig/1.1")
                self.assertEqual(gltf["asset"]["extras"]["skinning_mode"], "dqs")

    def test_93_mcp_domain_lod_and_uv_check_tools(self) -> None:
        from formalang.mcp_server import FormaMCPServer

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            srv = FormaMCPServer(allowed_roots=[ROOT, td_p])
            out_glb = td_p / "mcp_fish.glb"
            r_dom = srv.handle_message({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "forma_domain", "arguments": {"kind": "fish", "out": str(out_glb)}},
            })
            self.assertFalse(r_dom["result"]["isError"])
            self.assertTrue(out_glb.is_file())

            r_lod = srv.handle_message({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "forma_lod", "arguments": {"file": str(ROOT / "examples" / "table.forma")}},
            })
            self.assertFalse(r_lod["result"]["isError"])
            self.assertGreater(len(r_lod["result"]["structuredContent"]["parts"]), 0)

            r_uv = srv.handle_message({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "forma_uv_check", "arguments": {"file": str(ROOT / "examples" / "table.forma")}},
            })
            self.assertFalse(r_uv["result"]["isError"])
            self.assertTrue(all(p["has_uvs"] and p["all_finite"] for p in r_uv["result"]["structuredContent"]["parts"]))

    def test_94_forma_dsl_surface_and_grain_uv_builtins(self) -> None:
        from formalang.geometry import collect_meshes, validate_mesh

        src = """@version 1.2;
model aero_bird_part {
  param span: length = 400mm;
  shape body = fusiform(320mm, 90mm, 100mm, 10);
  shape wing = move(airfoil_wing(span, 120mm, 50mm, 80mm, 20mm), (30mm, 0mm, 10mm));
  shape fth = move(feather_blade(120mm, 20mm, 2mm, 5mm), (200mm, -100mm, 20mm));
  shape fin = move(fin_blade(80mm, 60mm, 4mm, 25mm), (0mm, -140mm, 30mm));
  shape asm = grain_uv(group([body, wing, fth, fin]), 500mm);
  output asm;
}
"""
        fir = self.compiler.compile_source(src, filename="aero_bird_part.forma")
        rep = self.evaluator.evaluate(fir)
        ms = collect_meshes(rep.output)
        self.assertEqual(len(ms), 4)
        for m in ms:
            t = validate_mesh(m)
            self.assertTrue(t.is_watertight and t.is_manifold and t.is_consistently_oriented, msg=m.name)
            self.assertIsNotNone(m.corner_uvs, msg=m.name)

    def test_95_external_trimesh_oracle_validation(self) -> None:
        import trimesh
        from formalang.domains import build_fish
        from formalang.export import export_glb
        from formalang.rigging import export_rigged_glb

        plate_src = (ROOT / "examples" / "mounting_plate.forma").read_text(encoding="utf-8")
        rep = self.evaluator.evaluate(self.compiler.compile_source(plate_src, filename="mounting_plate.forma"))
        with tempfile.TemporaryDirectory() as td:
            plate_glb = Path(td) / "plate.glb"
            export_glb(rep, plate_glb, write_manifest=False)
            scene = trimesh.load(str(plate_glb), force="scene")
            self.assertGreater(len(scene.geometry), 0)
            mesh = list(scene.geometry.values())[0]
            self.assertGreater(len(mesh.faces), 0)
            self.assertTrue(np.all(np.isfinite(mesh.vertices)))

            fish_glb = Path(td) / "fish.glb"
            export_rigged_glb(build_fish(), fish_glb)
            fscene = trimesh.load(str(fish_glb), force="scene")
            self.assertGreater(len(fscene.geometry), 0)

    def test_96_ai_benchmark_runner(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "ai_benchmark.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["all_valid"])
        self.assertEqual(data["fixtures_tested"], 5)

    # --- FormaLang v1.3.0 Audit Conformance Tests ---

    def test_97_occt_analytic_brep_partial_revolve_loft_scale_and_fallback(self) -> None:
        from formalang.brep_adapter import (
            detect_occt_backend,
            occt_build_shape,
            occt_export_analytic_step,
            occt_last_fallback_reason,
            occt_shape_volume_m3,
        )
        from formalang.export import export_step, validate_step

        backend = detect_occt_backend()
        # 1. Partial 90deg revolve: outer R=20mm, inner R=10mm, height=15mm -> V = 0.25 * pi * (400 - 100) * 15 mm^3
        src_rev = """@version 1.3;
model quarter_ring {
  shape prof = polygon([(10mm, 0mm), (20mm, 0mm), (20mm, 15mm), (10mm, 15mm)]);
  shape q = rotate(revolve(prof, 90deg, 32), (0, 0, 1), 30deg);
  output q;
}
"""
        rep_rev = self.evaluator.evaluate(self.compiler.compile_source(src_rev, filename="quarter_ring.forma"))
        expected_mm3 = 0.25 * math.pi * (20.0**2 - 10.0**2) * 15.0

        # 2. Expanded ops: rounded_rect + extrude, loft, non-uniform scale, mirror, radial_array, uv_unwrap
        src_cad = """@version 1.3;
model cad_combo {
  shape base = extrude(rounded_rect(60mm, 40mm, 6mm, 8), 10mm);
  shape boss = loft([polygon([(-8mm, -8mm), (8mm, -8mm), (8mm, 8mm), (-8mm, 8mm)]),
                     polygon([(-5mm, -5mm), (5mm, -5mm), (5mm, 5mm), (-5mm, 5mm)])], [10mm, 25mm]);
  shape ell = move(scale(sphere(6mm, 24, 12), (1.5, 1.0, 0.8)), (18mm, 0mm, 10mm));
  shape ell_m = mirror(ell, (1, 0, 0));
  shape pins = radial_array(move(cylinder(2mm, 12mm, 16), (0mm, 14mm, 6mm)), 4, (0, 0, 1), 360deg);
  shape body = uv_unwrap(union(union(base, boss), union(ell, ell_m)), 50mm);
  shape asm = group([body, pins]);
  output asm;
}
"""
        rep_cad = self.evaluator.evaluate(self.compiler.compile_source(src_cad, filename="cad_combo.forma"))

        # 3. Unsupported freeform twist must fall back cleanly without raising
        src_twist = """@version 1.3;
model twisted_bar {
  shape s = twist(box(20mm, 20mm, 60mm), 45deg);
  output s;
}
"""
        rep_twist = self.evaluator.evaluate(self.compiler.compile_source(src_twist, filename="twisted_bar.forma"))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            if backend["available"] and backend["binding"] == "OCP":
                sh_rev = occt_build_shape(rep_rev)
                self.assertIsNotNone(sh_rev, msg=occt_last_fallback_reason())
                occt_mm3 = occt_shape_volume_m3(sh_rev) * 1e9
                self.assertAlmostEqual(occt_mm3, expected_mm3, delta=expected_mm3 * 1e-4)

                sh_cad = occt_build_shape(rep_cad)
                self.assertIsNotNone(sh_cad, msg=occt_last_fallback_reason())
                self.assertAlmostEqual(occt_shape_volume_m3(sh_cad), rep_cad.volume_m3, delta=rep_cad.volume_m3 * 0.03)

                step_p = export_step(rep_rev, td_p / "quarter.step", prefer_occt=True)
                vres = validate_step(step_p)
                self.assertTrue(vres["valid"], msg=vres["errors"])
                self.assertTrue(vres["is_analytic_brep"])
                self.assertGreaterEqual(vres["analytic_surface_count"], 2)

                self.assertIsNone(occt_export_analytic_step(rep_twist, td_p / "no.step"))
                self.assertIn("twist", occt_last_fallback_reason() or "")

            fb_step = export_step(rep_twist, td_p / "fallback.step", prefer_occt=True)
            fb_val = validate_step(fb_step)
            self.assertTrue(fb_val["valid"], msg=fb_val["errors"])
            self.assertFalse(fb_val["is_analytic_brep"])

    def test_98_rigging_joint_limits_and_dqs_volume_preservation(self) -> None:
        from formalang.geometry import IndexedMesh
        from formalang.rigging import (
            Joint,
            RiggedAsset,
            bird_skeleton,
            compute_joint_skinning_matrices,
            fish_spine_skeleton,
            humanoid_skeleton,
            pose_skinned_vertices,
            quadruped_skeleton,
        )

        for sk_fn in (humanoid_skeleton, quadruped_skeleton, bird_skeleton, fish_spine_skeleton):
            joints = sk_fn()
            non_root = [j for j in joints if j.parent >= 0]
            self.assertTrue(all(j.rotation_limits_deg is not None for j in non_root), msg=sk_fn.__name__)

        # Clamping check: knee flexion limit is (0, 140)
        h_joints = humanoid_skeleton()
        _, applied = compute_joint_skinning_matrices(h_joints, {"shin_L": ((1, 0, 0), 220.0), "forearm_R": ((0, 0, 1), -45.0)})
        self.assertEqual(applied["shin_L"], 140.0)
        self.assertEqual(applied["forearm_R"], 0.0)

        # DQS vs LBS on a ring weighted 50/50 between two coaxial joints twisted 170 deg
        t = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ring = np.stack([0.1 * np.cos(t), 0.1 * np.sin(t), np.full_like(t, 0.5)], axis=1)
        mesh = IndexedMesh(
            vertices=ring,
            indices=np.zeros((0, 3), dtype=np.uint32),
            face_slots=np.zeros(0, dtype=np.int32),
            slot_names=["default"],
            representation="Mesh",
        )
        j_pair = [Joint("a", -1, (0.0, 0.0, 0.0)), Joint("b", 0, (0.0, 0.0, 1.0))]
        J = np.zeros((24, 4), dtype=np.uint16)
        J[:, 1] = 1
        W = np.zeros((24, 4), dtype=np.float32)
        W[:, 0] = 0.5
        W[:, 1] = 0.5
        asset = RiggedAsset("tube_ring", mesh, j_pair, J, W)

        v_lbs = pose_skinned_vertices(asset, {"b": ((0, 0, 1), 170.0)}, mode="lbs")
        v_dqs = pose_skinned_vertices(asset, {"b": ((0, 0, 1), 170.0)}, mode="dqs")
        r_lbs = float(np.linalg.norm(v_lbs[:, :2], axis=1).min())
        r_dqs = float(np.linalg.norm(v_dqs[:, :2], axis=1).min())
        self.assertLess(r_lbs, 0.02)  # LBS candy-wrapper collapse
        self.assertAlmostEqual(r_dqs, 0.10, places=5)  # DQS preserves exact radius

        # Rigid pose: LBS and DQS must agree to machine epsilon
        W_rigid = np.zeros_like(W)
        W_rigid[:, 0] = 1.0
        rigid_asset = RiggedAsset("rigid_ring", mesh, [Joint("a", -1, (0.2, -0.1, 0.3))], np.zeros_like(J), W_rigid)
        r1 = pose_skinned_vertices(rigid_asset, {"a": ((1, 2, -1), 67.0)}, mode="lbs")
        r2 = pose_skinned_vertices(rigid_asset, {"a": ((1, 2, -1), 67.0)}, mode="dqs")
        self.assertLess(float(np.max(np.abs(r1 - r2))), 1e-12)

    def test_99_multi_slot_area_weighted_mass_and_metrology(self) -> None:
        from formalang.bom import effective_density_g_cm3, generate_bom
        from formalang.brep_adapter import compute_precision_metrology

        src = """@version 1.3;
model bimetal {
  shape a = box(20mm, 20mm, 20mm);
  shape b = move(box(20mm, 20mm, 20mm), (20mm, 0mm, 0mm));
  slot a = "steel";
  slot b = "oak";
  shape u = union(a, b);
  output u;
}
"""
        rep = self.evaluator.evaluate(self.compiler.compile_source(src, filename="bimetal.forma"))
        bom = generate_bom(rep)
        part = bom["parts"][0]
        if len(part["slot_areas_cm2"]) > 1:
            self.assertEqual(part["mass_model"], "area_weighted_slot_estimate")
            # Equal exposed surface areas of steel (7.85) and oak (0.72) -> average ~4.285 g/cm3
            self.assertAlmostEqual(part["density_g_cm3"], 0.5 * (7.85 + 0.72), places=2)
            met = compute_precision_metrology(rep)
            self.assertAlmostEqual(met["total_mass_g"], bom["totals"]["mass_g"], delta=0.05)
        else:
            # Verify direct helper on an explicit two-slot mesh regardless of CSG backend face_id merging
            m = make_box(0.02, 0.02, 0.02)
            m.slot_names = ["steel", "oak"]
            m.face_slots = np.array([0] * 6 + [1] * 6, dtype=np.int32)
            dens, model = effective_density_g_cm3(m)
            self.assertEqual(model, "area_weighted_slot_estimate")
            self.assertAlmostEqual(dens, 0.5 * (7.85 + 0.72), places=3)

    def test_100_domain_fir_builtins_patch_inspect_and_lsp(self) -> None:
        from formalang.lsp import BUILTIN_DOCS, FormaLSPServer
        from formalang.patch import preview_patch, source_revision_id

        src = """@version 1.3;
model gallery_scene {
  param chair_w: length = 760mm;
  shape h = human_figure(1750mm, 1.0, 14);
  shape q = move(quadruped_figure(700mm, 360mm, 14), (1200mm, 0mm, 0mm));
  shape b = move(bird_figure(360mm, 960mm, 6), (0mm, 1200mm, 900mm));
  shape f = move(fish_figure(600mm, 140mm), (0mm, -1200mm, 400mm));
  shape c = move(armchair(chair_w, 800mm, 820mm), (-1200mm, 0mm, 0mm));
  shape v = move(sports_coupe(4400mm, 1920mm, 1280mm), (0mm, 3500mm, 0mm));
  shape scene = group([h, q, b, f, c, v]);
  output scene;
}
"""
        fir = self.compiler.compile_source(src, filename="gallery_scene.forma")
        rep = self.evaluator.evaluate(fir)
        self.assertGreater(rep.total_triangles, 1000)

        # Transactional patch on a domain builtin parameter
        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": source_revision_id(src),
            "operations": [
                {"op": "set_parameter", "model": "gallery_scene", "parameter": "chair_w", "value": {"number": 920, "unit": "mm"}}
            ],
        }
        prev = preview_patch(src, patch_doc, filename="gallery_scene.forma")
        self.assertGreater(prev.after_report.bounds_max[0] - prev.after_report.bounds_min[0], rep.bounds_max[0] - rep.bounds_min[0])

        # CLI `forma inspect` regression test (FIRDocument UnboundLocalError fix)
        with tempfile.TemporaryDirectory() as td:
            fir_p = Path(td) / "scene.fir"
            fir_p.write_text(fir.to_json(indent=2), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "formalang", "inspect", str(fir_p), "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            inspected = json.loads(proc.stdout)
            self.assertEqual(inspected["model_name"], "gallery_scene")

        # LSP completion includes all 42 builtins (surface + domain)
        self.assertEqual(len(BUILTIN_DOCS), 42)
        lsp = FormaLSPServer()
        comp = lsp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "textDocument/completion", "params": {}})[0]
        labels = {it["label"] for it in comp["result"]["items"]}
        for expected in ("grain_uv", "airfoil_wing", "feather_blade", "fusiform", "fin_blade", "human_figure", "sports_coupe"):
            self.assertIn(expected, labels)

    def test_101_webgl_studio_and_preview_offline_and_js_validity(self) -> None:
        import re
        import shutil
        from formalang.preview import generate_html_preview
        from formalang.studio import generate_standalone_studio_html

        rep = self.evaluator.evaluate(self.compiler.compile_source((ROOT / "examples" / "table.forma").read_text(encoding="utf-8")))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prev_html = generate_html_preview(rep, td_p / "prev.html", source_text="// table").read_text(encoding="utf-8")
            stud_html = generate_standalone_studio_html(td_p / "studio.html").read_text(encoding="utf-8")
            for html in (prev_html, stud_html):
                self.assertIn("webgl2", html)
                self.assertIn("Canvas2D Fallback", html)
                self.assertIn('role="img"', html)
                self.assertNotIn("https://", html)
            self.assertIn("getElementById('m-mass').textContent", stud_html)

            node_bin = shutil.which("node")
            if node_bin:
                for tag, html in (("prev", prev_html), ("studio", stud_html)):
                    m = re.search(r"<script>(.*)</script>", html, re.S)
                    self.assertIsNotNone(m)
                    js_p = td_p / f"{tag}.js"
                    js_p.write_text(m.group(1), encoding="utf-8")
                    r = subprocess.run([node_bin, "--check", str(js_p)], capture_output=True, text=True, check=False)
                    self.assertEqual(r.returncode, 0, msg=r.stderr)

    def test_102_rigged_glb_khronos_validation_and_tamper_detection(self) -> None:
        from formalang.domains import build_fish, build_human_figure
        from formalang.export import validate_glb
        from formalang.rigging import export_rigged_glb

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            h_glb = export_rigged_glb(build_human_figure(resolution=16), td_p / "human.glb")
            h_val = validate_glb(h_glb)
            self.assertTrue(h_val["valid"], msg=h_val["errors"])
            self.assertEqual(h_val["skin_count"], 1)
            self.assertEqual(h_val["joint_count"], 19)
            self.assertEqual(h_val["kine_contract"], "omega.kine.rig/1.1")

            f_asset = build_fish()
            f_glb = export_rigged_glb(f_asset, td_p / "fish.glb")
            f_val = validate_glb(f_glb)
            self.assertTrue(f_val["valid"], msg=f_val["errors"])
            self.assertEqual(f_val["morph_target_count"], 2)

            # Tamper with WEIGHTS_0 so rows sum to 2.0 -> validate_glb must reject
            f_asset.skin_weights = f_asset.skin_weights * np.float32(2.0)
            bad_glb = export_rigged_glb(f_asset, td_p / "bad_fish.glb")
            bad_val = validate_glb(bad_glb)
            self.assertFalse(bad_val["valid"])
            self.assertTrue(any("WEIGHTS_0" in e for e in bad_val["errors"]), msg=bad_val["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

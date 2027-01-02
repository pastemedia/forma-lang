"""FormaLang v1.0.0 Precision Metrology & Analytic B-Rep / OCCT Backend Adapter.

Computes exact mesh mass properties (signed volume, centre of mass, inertia tensor via Mirtich/Blow
tetrahedral integration) and compares polygonal tessellation against analytic primitive formulas
(cylinder, sphere, box) while exposing a clean OCCT detection hook when OCP/OCC.Core is installed.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bom import _density_for_slot, _mesh_primary_slot
from .eval import EvaluationReport
from .geometry import IndexedMesh, collect_meshes, detect_csg_backend, validate_mesh


def detect_occt_backend() -> Dict[str, Any]:
    """Detect whether Open CASCADE Python bindings (OCP or OCC.Core) are available in this environment."""
    for mod in ("OCP", "OCC"):
        if importlib.util.find_spec(mod) is not None:
            return {"available": True, "binding": mod.split(".")[0], "mode": "occt_native"}
    return {"available": False, "binding": None, "mode": "omega_analytic_hybrid"}


def compute_mesh_mass_properties(mesh: IndexedMesh, density_kg_m3: float) -> Dict[str, Any]:
    """Exact tetrahedral integration of volume, centre of mass, and 3x3 inertia tensor in SI units."""
    topo = validate_mesh(mesh)
    is_valid_solid = bool(topo.is_watertight and topo.is_consistently_oriented and topo.signed_volume > 0.0)
    warnings: List[str] = []
    if not topo.is_watertight:
        warnings.append("Mesh is not watertight; mass properties are approximate.")
    if not topo.is_consistently_oriented:
        warnings.append("Mesh has inconsistent winding; signed volume may be invalid.")
    if topo.signed_volume < 0.0:
        warnings.append("Mesh has negative signed volume (inward winding).")

    verts = mesh.vertices.astype(np.float64)
    tris = mesh.indices.astype(np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # Signed tetrahedron volumes relative to origin: det([v0, v1, v2]) / 6
    cross12 = np.cross(v1, v2)
    det = np.einsum("ij,ij->i", v0, cross12)
    vols = det / 6.0
    total_vol = float(np.sum(vols))

    if abs(total_vol) <= 1e-18:
        return {
            "volume_m3": 0.0,
            "mass_kg": 0.0,
            "center_of_mass_m": [0.0, 0.0, 0.0],
            "inertia_tensor_kg_m2": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "valid_solid": is_valid_solid,
            "warnings": warnings,
        }

    # Centre of mass: sum(vol_i * (v0 + v1 + v2) / 4) / total_vol
    tet_centroids = (v0 + v1 + v2) * 0.25
    com = np.sum(vols[:, None] * tet_centroids, axis=0) / total_vol

    # Shift vertices to centre of mass for central inertia tensor
    a = v0 - com
    b = v1 - com
    c = v2 - com

    # Covariance matrix of a tetrahedron (0, a, b, c):
    # C = sum(vol_i / 20 * (2*(a a^T + b b^T + c c^T) + sym(a b^T + b c^T + c a^T)))
    cov = np.zeros((3, 3), dtype=np.float64)
    w = vols * (density_kg_m3 / 20.0)
    for p in range(3):
        for q in range(p, 3):
            term = (
                2.0 * (a[:, p] * a[:, q] + b[:, p] * b[:, q] + c[:, p] * c[:, q])
                + (a[:, p] * b[:, q] + b[:, p] * a[:, q])
                + (b[:, p] * c[:, q] + c[:, p] * b[:, q])
                + (c[:, p] * a[:, q] + a[:, p] * c[:, q])
            )
            val = float(np.sum(w * term))
            cov[p, q] = val
            cov[q, p] = val

    trace_cov = float(np.trace(cov))
    inertia = np.eye(3, dtype=np.float64) * trace_cov - cov

    return {
        "volume_m3": total_vol,
        "mass_kg": total_vol * density_kg_m3,
        "center_of_mass_m": [float(com[0]), float(com[1]), float(com[2])],
        "inertia_tensor_kg_m2": [[float(inertia[r, c_]) for c_ in range(3)] for r in range(3)],
        "valid_solid": is_valid_solid,
        "warnings": warnings,
    }


def compute_analytic_tessellation_audit(report: EvaluationReport) -> List[Dict[str, Any]]:
    """Compare analytic primitive volume against polygonal tessellation for primitives in the FIR graph."""
    audits: List[Dict[str, Any]] = []
    for node in report.fir.nodes:
        op = node.operation_kind
        p = node.typed_parameters
        if op == "cylinder":
            r = float(p["r"])
            h = float(p["h"])
            segs = int(p["segments"])
            analytic_v = math.pi * r * r * h
            poly_v = 0.5 * segs * r * r * math.sin(2.0 * math.pi / segs) * h
            err_pct = abs(analytic_v - poly_v) / max(analytic_v, 1e-18) * 100.0
            chord_err_mm = r * (1.0 - math.cos(math.pi / segs)) * 1000.0
            audits.append(
                {
                    "node": node.name,
                    "operation": "cylinder",
                    "segments": segs,
                    "analytic_volume_mm3": round(analytic_v * 1e9, 4),
                    "tessellated_volume_mm3": round(poly_v * 1e9, 4),
                    "volume_error_pct": round(err_pct, 5),
                    "max_chord_error_mm": round(chord_err_mm, 5),
                }
            )
        elif op == "sphere":
            r = float(p["r"])
            segs = int(p["segments"])
            rings = int(p.get("rings", max(8, segs // 2)))
            analytic_v = (4.0 / 3.0) * math.pi * (r**3)
            # UV-sphere frustum volume summation matching primitive sampling
            poly_v = 0.0
            for i in range(rings):
                phi0 = math.pi * i / rings
                phi1 = math.pi * (i + 1) / rings
                r0 = r * math.sin(phi0)
                r1 = r * math.sin(phi1)
                dz = r * (math.cos(phi0) - math.cos(phi1))
                # Inscribed n-gon frustum volume
                area_factor = 0.5 * segs * math.sin(2.0 * math.pi / segs)
                a0 = area_factor * r0 * r0
                a1 = area_factor * r1 * r1
                poly_v += (dz / 3.0) * (a0 + a1 + math.sqrt(max(0.0, a0 * a1)))
            err_pct = abs(analytic_v - poly_v) / max(analytic_v, 1e-18) * 100.0
            chord_err_mm = r * (1.0 - math.cos(math.pi / segs)) * 1000.0
            audits.append(
                {
                    "node": node.name,
                    "operation": "sphere",
                    "segments": segs,
                    "rings": rings,
                    "analytic_volume_mm3": round(analytic_v * 1e9, 4),
                    "tessellated_volume_mm3": round(poly_v * 1e9, 4),
                    "volume_error_pct": round(err_pct, 5),
                    "max_chord_error_mm": round(chord_err_mm, 5),
                }
            )
    return audits


def compute_precision_metrology(report: EvaluationReport) -> Dict[str, Any]:
    """Compute assembly-level centre of mass, mass, inertia tensor, and B-Rep tessellation audit."""
    meshes = collect_meshes(report.output)
    total_mass = 0.0
    total_vol = 0.0
    all_valid_solids = True
    multi_slot_approx = False
    warnings: List[str] = []
    weighted_com = np.zeros(3, dtype=np.float64)
    part_props: List[Tuple[float, np.ndarray, np.ndarray]] = []

    for mesh in meshes:
        slot = _mesh_primary_slot(mesh)
        if len(set(mesh.slot_names)) > 1:
            multi_slot_approx = True
            warnings.append(
                f"Part '{mesh.name}' has multiple material slots ({list(mesh.slot_names)}); using primary slot '{slot}' density."
            )
        density_kg_m3 = _density_for_slot(slot) * 1000.0
        mp = compute_mesh_mass_properties(mesh, density_kg_m3)
        if not mp["valid_solid"]:
            all_valid_solids = False
            for w in mp["warnings"]:
                warnings.append(f"Part '{mesh.name}': {w}")
        m = mp["mass_kg"]
        c = np.asarray(mp["center_of_mass_m"], dtype=np.float64)
        I = np.asarray(mp["inertia_tensor_kg_m2"], dtype=np.float64)
        total_mass += m
        total_vol += mp["volume_m3"]
        weighted_com += m * c
        part_props.append((m, c, I))

    asm_com = weighted_com / total_mass if total_mass > 1e-18 else np.zeros(3, dtype=np.float64)

    # Parallel-axis theorem to assemble total inertia tensor about assembly centre of mass
    asm_inertia = np.zeros((3, 3), dtype=np.float64)
    for m, c, I in part_props:
        d = c - asm_com
        d2 = float(np.dot(d, d))
        asm_inertia += I + m * (d2 * np.eye(3) - np.outer(d, d))

    eigvals = np.linalg.eigvalsh(asm_inertia)

    return {
        "schema": "forma.metrology/1.0",
        "model_name": report.fir.model_name,
        "csg_backend": detect_csg_backend(),
        "brep_backend": detect_occt_backend(),
        "all_valid_solids": all_valid_solids,
        "multi_slot_density_approximation": multi_slot_approx,
        "warnings": warnings,
        "total_volume_cm3": round(total_vol * 1e6, 4),
        "total_mass_g": round(total_mass * 1000.0, 3),
        "center_of_mass_mm": [round(float(x * 1000.0), 4) for x in asm_com],
        "inertia_tensor_g_mm2": [
            [round(float(asm_inertia[r, c_] * 1e9), 3) for c_ in range(3)] for r in range(3)
        ],
        "principal_moments_g_mm2": [round(float(v * 1e9), 3) for v in eigvals],
        "tessellation_audit": compute_analytic_tessellation_audit(report),
    }


def occt_export_analytic_step(report: EvaluationReport, out_path: Path) -> Optional[Path]:
    """Export true analytic B-Rep STEP AP214 by evaluating the FIR DAG when Open CASCADE (OCP) is installed.

    Supports: box, cylinder, sphere, move, rotate, scale (uniform), union, difference, intersect, group.
    Returns None cleanly if OCP is unavailable or if the model contains an unsupported node, so callers
    can fall back honestly to the faceted AP214 mesh exporter instead of emitting partial geometry.
    """
    backend = detect_occt_backend()
    if not backend["available"] or backend["binding"] != "OCP":
        return None
    try:
        from OCP.BRep import BRep_Builder  # type: ignore
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse  # type: ignore
        from OCP.BRepBuilderAPI import (  # type: ignore
            BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_MakePolygon,
            BRepBuilderAPI_Transform,
        )
        from OCP.BRepPrimAPI import (  # type: ignore
            BRepPrimAPI_MakeBox,
            BRepPrimAPI_MakeCylinder,
            BRepPrimAPI_MakePrism,
            BRepPrimAPI_MakeRevol,
            BRepPrimAPI_MakeSphere,
        )
        from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # type: ignore
        from OCP.IFSelect import IFSelect_RetDone  # type: ignore
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # type: ignore
        from OCP.TopoDS import TopoDS_Compound  # type: ignore
    except ImportError:
        return None

    node_map = {n.stable_id: n for n in report.fir.nodes}
    root_id = report.fir.output_id
    if root_id not in node_map:
        return None

    cache: Dict[str, Any] = {}

    def _make_face_xy(pts_2d: Any) -> Any:
        poly = BRepBuilderAPI_MakePolygon()
        for pt in pts_2d:
            poly.Add(gp_Pnt(float(pt[0]) * 1000.0, float(pt[1]) * 1000.0, 0.0))
        poly.Close()
        if not poly.IsDone():
            return None
        face = BRepBuilderAPI_MakeFace(poly.Wire())
        return face.Face() if face.IsDone() else None

    def _eval(nid: str) -> Any:
        if nid in cache:
            return cache[nid]
        node = node_map.get(nid)
        if node is None:
            return None
        op = node.operation_kind
        p = node.typed_parameters
        ops = node.operand_ids

        if op == "box":
            x, y, z = float(p["x"]) * 1000.0, float(p["y"]) * 1000.0, float(p["z"]) * 1000.0
            shape = BRepPrimAPI_MakeBox(gp_Pnt(-x / 2, -y / 2, -z / 2), x, y, z).Shape()
        elif op == "cylinder":
            r, h = float(p["r"]) * 1000.0, float(p["h"]) * 1000.0
            ax = gp_Ax2(gp_Pnt(0.0, 0.0, -h / 2), gp_Dir(0.0, 0.0, 1.0))
            shape = BRepPrimAPI_MakeCylinder(ax, r, h).Shape()
        elif op == "sphere":
            r = float(p["r"]) * 1000.0
            shape = BRepPrimAPI_MakeSphere(r).Shape()
        elif op == "extrude" and len(ops) == 1:
            prof_node = node_map.get(ops[0])
            if prof_node is None or "points" not in prof_node.typed_parameters:
                return None
            face = _make_face_xy(prof_node.typed_parameters["points"])
            if face is None:
                return None
            h = float(p["h"]) * 1000.0
            shape = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, h)).Shape()
        elif op == "revolve" and len(ops) == 1:
            prof_node = node_map.get(ops[0])
            if prof_node is None or "points" not in prof_node.typed_parameters:
                return None
            poly = BRepBuilderAPI_MakePolygon()
            for pt in prof_node.typed_parameters["points"]:
                poly.Add(gp_Pnt(float(pt[0]) * 1000.0, 0.0, float(pt[1]) * 1000.0))
            poly.Close()
            if not poly.IsDone():
                return None
            face = BRepBuilderAPI_MakeFace(poly.Wire())
            if not face.IsDone():
                return None
            ang = float(p.get("angle", 2.0 * math.pi))
            shape = BRepPrimAPI_MakeRevol(face.Face(), gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), ang).Shape()
        elif op == "move" and len(ops) == 1:
            child = _eval(ops[0])
            if child is None:
                return None
            dx, dy, dz = (float(v) * 1000.0 for v in p["delta"])
            tr = gp_Trsf()
            tr.SetTranslation(gp_Vec(dx, dy, dz))
            shape = BRepBuilderAPI_Transform(child, tr, True).Shape()
        elif op == "rotate" and len(ops) == 1:
            child = _eval(ops[0])
            if child is None:
                return None
            ax_v = [float(v) for v in p["axis"]]
            ang = float(p["angle"])
            tr = gp_Trsf()
            tr.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(ax_v[0], ax_v[1], ax_v[2])), ang)
            shape = BRepBuilderAPI_Transform(child, tr, True).Shape()
        elif op == "scale" and len(ops) == 1:
            child = _eval(ops[0])
            if child is None:
                return None
            f = p["factor"]
            if isinstance(f, (list, tuple)):
                if not (abs(f[0] - f[1]) < 1e-12 and abs(f[1] - f[2]) < 1e-12):
                    return None
                sf = float(f[0])
            else:
                sf = float(f)
            if sf <= 0.0:
                return None
            tr = gp_Trsf()
            tr.SetScale(gp_Pnt(0.0, 0.0, 0.0), sf)
            shape = BRepBuilderAPI_Transform(child, tr, True).Shape()
        elif op in ("union", "difference", "intersect") and len(ops) == 2:
            sa, sb = _eval(ops[0]), _eval(ops[1])
            if sa is None or sb is None:
                return None
            if op == "union":
                algo = BRepAlgoAPI_Fuse(sa, sb)
            elif op == "difference":
                algo = BRepAlgoAPI_Cut(sa, sb)
            else:
                algo = BRepAlgoAPI_Common(sa, sb)
            algo.Build()
            if not algo.IsDone():
                return None
            shape = algo.Shape()
        elif op == "group":
            builder = BRep_Builder()
            comp = TopoDS_Compound()
            builder.MakeCompound(comp)
            for cid in ops:
                cs = _eval(cid)
                if cs is None:
                    return None
                builder.Add(comp, cs)
            shape = comp
        else:
            return None

        cache[nid] = shape
        return shape

    root_shape = _eval(root_id)
    if root_shape is None:
        return None
    writer = STEPControl_Writer()
    writer.Transfer(root_shape, STEPControl_AsIs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    status = writer.Write(str(out_path))
    if status != IFSelect_RetDone:
        return None
    return out_path

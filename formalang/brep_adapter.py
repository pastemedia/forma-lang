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

from .bom import effective_density_g_cm3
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
        density_g_cm3, mass_model = effective_density_g_cm3(mesh)
        if mass_model == "area_weighted_slot_estimate":
            multi_slot_approx = True
            warnings.append(
                f"Part '{mesh.name}' has multiple material slots ({list(mesh.slot_names)}); "
                f"density {density_g_cm3:.4f} g/cm3 is an area-weighted estimate."
            )
        density_kg_m3 = density_g_cm3 * 1000.0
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


OCCT_SUPPORTED_OPS = frozenset(
    {
        "box", "cylinder", "sphere",
        "polygon", "rounded_rect", "bezier_profile", "fillet_profile", "svg_profile",
        "extrude", "revolve", "loft",
        "move", "rotate", "scale", "mirror",
        "linear_array", "radial_array",
        "union", "difference", "intersect", "group",
        # Appearance-only ops: UV parameterisation does not change the analytic solid.
        "uv_unwrap", "grain_uv",
    }
)

_LAST_OCCT_FALLBACK_REASON: Optional[str] = None


def occt_last_fallback_reason() -> Optional[str]:
    """Return why the most recent occt_export_analytic_step/occt_build_shape call fell back (None on success)."""
    return _LAST_OCCT_FALLBACK_REASON


def _set_reason(reason: Optional[str]) -> None:
    global _LAST_OCCT_FALLBACK_REASON
    _LAST_OCCT_FALLBACK_REASON = reason


def _silence_occt_messenger() -> None:
    """Keep OCCT's default messenger from printing transfer statistics to stdout (breaks MCP/JSON stdio)."""
    try:
        from OCP.Message import Message, Message_Gravity  # type: ignore

        printers = Message.DefaultMessenger_s().Printers()
        for i in range(1, printers.Length() + 1):
            printers.Value(i).SetTraceLevel(Message_Gravity.Message_Fail)
    except Exception:
        pass


def occt_build_shape(report: EvaluationReport) -> Optional[Any]:
    """Evaluate the FIR DAG into an Open CASCADE TopoDS_Shape (millimetres), or None with a recorded reason.

    Parameter keys mirror exactly what ``sema.py`` emits (``angle_rad``, ``factors``, ``normal``, ``delta``,
    ``heights``...). Any unsupported node, OCCT failure, or invalid result yields None so callers can fall back
    to the faceted exporter instead of emitting partial geometry. Never raises.
    """
    _set_reason(None)
    backend = detect_occt_backend()
    if not backend["available"] or backend["binding"] != "OCP":
        _set_reason("OCP (cadquery-ocp) not installed")
        return None
    try:
        from OCP.BRep import BRep_Builder  # type: ignore
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse  # type: ignore
        from OCP.BRepBuilderAPI import (  # type: ignore
            BRepBuilderAPI_GTransform,
            BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_MakePolygon,
            BRepBuilderAPI_Transform,
        )
        from OCP.BRepCheck import BRepCheck_Analyzer  # type: ignore
        from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # type: ignore
        from OCP.BRepPrimAPI import (  # type: ignore
            BRepPrimAPI_MakeBox,
            BRepPrimAPI_MakeCylinder,
            BRepPrimAPI_MakePrism,
            BRepPrimAPI_MakeRevol,
            BRepPrimAPI_MakeSphere,
        )
        from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_GTrsf, gp_Mat, gp_Pnt, gp_Trsf, gp_Vec, gp_XYZ  # type: ignore
        from OCP.TopoDS import TopoDS_Compound  # type: ignore
    except ImportError as exc:
        _set_reason(f"OCP import failed: {exc}")
        return None
    _silence_occt_messenger()

    from .geometry import (
        Profile2D,
        fillet_profile,
        import_svg_profile,
        make_bezier_profile,
        make_polygon_profile,
        make_rounded_rect_profile,
    )

    node_map = {n.stable_id: n for n in report.fir.nodes}
    root_id = report.fir.output_node_id
    if root_id not in node_map:
        _set_reason(f"output node {root_id!r} not found in FIR")
        return None

    class _Unsupported(Exception):
        pass

    prof_cache: Dict[str, Any] = {}
    cache: Dict[str, Any] = {}

    def _profile(nid: str) -> Any:
        if nid in prof_cache:
            return prof_cache[nid]
        node = node_map[nid]
        op, p = node.operation_kind, node.typed_parameters
        if op == "polygon":
            prof = make_polygon_profile(p["points"])
        elif op == "rounded_rect":
            prof = make_rounded_rect_profile(float(p["w"]), float(p["d"]), float(p["radius"]), int(p["segments"]))
        elif op == "bezier_profile":
            prof = make_bezier_profile(p["points"], int(p["segments"]))
        elif op == "fillet_profile":
            prof = fillet_profile(_profile(node.operand_ids[0]), float(p["radius"]), int(p["segments"]))
        elif op == "svg_profile":
            prof = import_svg_profile(Path(p["path"]), scale_m_per_unit=float(p["scale_m"]))
        else:
            raise _Unsupported(f"profile op '{op}'")
        if not isinstance(prof, Profile2D):
            raise _Unsupported(f"profile op '{op}' did not produce Profile2D")
        prof_cache[nid] = prof
        return prof

    def _wire(pts_3d: List[Tuple[float, float, float]]) -> Any:
        poly = BRepBuilderAPI_MakePolygon()
        for x, y, z in pts_3d:
            poly.Add(gp_Pnt(x * 1000.0, y * 1000.0, z * 1000.0))
        poly.Close()
        if not poly.IsDone():
            raise _Unsupported("polygon wire construction failed")
        return poly.Wire()

    def _face(wire: Any) -> Any:
        mf = BRepBuilderAPI_MakeFace(wire, True)
        if not mf.IsDone():
            raise _Unsupported("planar face construction failed")
        return mf.Face()

    def _apply(shape: Any, tr: Any) -> Any:
        return BRepBuilderAPI_Transform(shape, tr, True).Shape()

    def _translate(shape: Any, d: Any) -> Any:
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(float(d[0]) * 1000.0, float(d[1]) * 1000.0, float(d[2]) * 1000.0))
        return _apply(shape, tr)

    def _rotate(shape: Any, axis: Any, ang: float) -> Any:
        tr = gp_Trsf()
        tr.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(float(axis[0]), float(axis[1]), float(axis[2]))), ang)
        return _apply(shape, tr)

    def _compound(shapes: List[Any]) -> Any:
        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        for sh in shapes:
            builder.Add(comp, sh)
        return comp

    def _eval(nid: str) -> Any:
        if nid in cache:
            return cache[nid]
        node = node_map.get(nid)
        if node is None:
            raise _Unsupported(f"dangling operand {nid!r}")
        op = node.operation_kind
        p = node.typed_parameters
        ops = node.operand_ids
        if op not in OCCT_SUPPORTED_OPS:
            raise _Unsupported(f"operation '{op}' (node '{node.name}') has no analytic OCCT mapping")

        if op == "box":
            x, y, z = float(p["x"]) * 1000.0, float(p["y"]) * 1000.0, float(p["z"]) * 1000.0
            shape = BRepPrimAPI_MakeBox(gp_Pnt(-x / 2, -y / 2, -z / 2), x, y, z).Shape()
        elif op == "cylinder":
            r, h = float(p["r"]) * 1000.0, float(p["h"]) * 1000.0
            shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -h / 2), gp_Dir(0.0, 0.0, 1.0)), r, h).Shape()
        elif op == "sphere":
            shape = BRepPrimAPI_MakeSphere(float(p["r"]) * 1000.0).Shape()
        elif op in ("polygon", "rounded_rect", "bezier_profile", "fillet_profile", "svg_profile"):
            raise _Unsupported(f"bare profile '{op}' is not a solid")
        elif op == "extrude":
            pts = _profile(ops[0]).points
            face = _face(_wire([(float(a), float(b), 0.0) for a, b in pts]))
            shape = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, float(p["h"]) * 1000.0)).Shape()
        elif op == "revolve":
            # Matches geometry.revolve_profile: profile in XZ half-plane (r = x >= 0, z = y), revolved about +Z.
            pts = _profile(ops[0]).points
            face = _face(_wire([(float(a), 0.0, float(b)) for a, b in pts]))
            ang = float(p["angle_rad"])
            ax = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
            if abs(ang - 2.0 * math.pi) < 1e-7:
                shape = BRepPrimAPI_MakeRevol(face, ax).Shape()
            else:
                shape = BRepPrimAPI_MakeRevol(face, ax, ang).Shape()
        elif op == "loft":
            heights = [float(h) for h in p["heights"]]
            ts = BRepOffsetAPI_ThruSections(True, True)  # solid, ruled (matches the mesh loft's straight rulings)
            for oid, hz in zip(ops, heights):
                ts.AddWire(_wire([(float(a), float(b), hz) for a, b in _profile(oid).points]))
            ts.Build()
            if not ts.IsDone():
                raise _Unsupported("ThruSections loft failed")
            shape = ts.Shape()
        elif op == "move":
            shape = _translate(_eval(ops[0]), p["delta"])
        elif op == "rotate":
            shape = _rotate(_eval(ops[0]), p["axis"], float(p["angle_rad"]))
        elif op == "scale":
            child = _eval(ops[0])
            f = [float(v) for v in p["factors"]]
            if min(f) <= 0.0:
                raise _Unsupported("non-positive scale factor")
            if abs(f[0] - f[1]) < 1e-12 and abs(f[1] - f[2]) < 1e-12:
                tr = gp_Trsf()
                tr.SetScale(gp_Pnt(0.0, 0.0, 0.0), f[0])
                shape = _apply(child, tr)
            else:
                gt = gp_GTrsf()
                gt.SetVectorialPart(gp_Mat(f[0], 0.0, 0.0, 0.0, f[1], 0.0, 0.0, 0.0, f[2]))
                gt.SetTranslationPart(gp_XYZ(0.0, 0.0, 0.0))
                shape = BRepBuilderAPI_GTransform(child, gt, True).Shape()
        elif op == "mirror":
            n = [float(v) for v in p["normal"]]
            tr = gp_Trsf()
            tr.SetMirror(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(n[0], n[1], n[2])))
            shape = _apply(_eval(ops[0]), tr)
        elif op == "linear_array":
            child = _eval(ops[0])
            step = [float(v) for v in p["step"]]
            shape = _compound([_translate(child, [s * i for s in step]) for i in range(int(p["count"]))])
        elif op == "radial_array":
            child = _eval(ops[0])
            count = int(p["count"])
            total = float(p["total_angle_rad"])
            denom = count if abs(total - 2.0 * math.pi) < 1e-6 else max(1, count - 1)
            shape = _compound([_rotate(child, p["axis"], total * i / denom) for i in range(count)])
        elif op in ("union", "difference", "intersect"):
            sa, sb = _eval(ops[0]), _eval(ops[1])
            algo = {"union": BRepAlgoAPI_Fuse, "difference": BRepAlgoAPI_Cut, "intersect": BRepAlgoAPI_Common}[op](sa, sb)
            if not algo.IsDone():
                raise _Unsupported(f"OCCT boolean '{op}' failed (node '{node.name}')")
            shape = algo.Shape()
        elif op == "group":
            shape = _compound([_eval(cid) for cid in ops])
        elif op in ("uv_unwrap", "grain_uv"):
            shape = _eval(ops[0])
        else:  # pragma: no cover - guarded by OCCT_SUPPORTED_OPS
            raise _Unsupported(f"operation '{op}'")

        cache[nid] = shape
        return shape

    try:
        root_shape = _eval(root_id)
    except _Unsupported as exc:
        _set_reason(str(exc))
        return None
    except Exception as exc:  # KeyError / OCCT StdFail / geometry errors must never escape to callers
        _set_reason(f"{type(exc).__name__}: {exc}")
        return None
    if not BRepCheck_Analyzer(root_shape).IsValid():
        _set_reason("BRepCheck_Analyzer reports invalid shape")
        return None
    return root_shape


def occt_shape_volume_m3(shape: Any) -> float:
    """Exact analytic volume of an OCCT shape built by occt_build_shape (converted mm^3 -> m^3)."""
    from OCP.BRepGProp import BRepGProp  # type: ignore
    from OCP.GProp import GProp_GProps  # type: ignore

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass()) * 1e-9


def occt_export_analytic_step(report: EvaluationReport, out_path: Path) -> Optional[Path]:
    """Export a true analytic B-Rep STEP AP214 file via Open CASCADE when OCP is installed.

    Supported ops: see ``OCCT_SUPPORTED_OPS``. Returns None (and records ``occt_last_fallback_reason()``)
    if OCP is unavailable, a node is unsupported, or OCCT fails — never raises, never writes partial geometry.
    """
    shape = occt_build_shape(report)
    if shape is None:
        return None
    try:
        from OCP.IFSelect import IFSelect_RetDone  # type: ignore
        from OCP.Interface import Interface_Static  # type: ignore
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer  # type: ignore

        Interface_Static.SetCVal_s("write.step.unit", "MM")
        Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if writer.Write(str(out_path)) != IFSelect_RetDone:
            _set_reason("STEPControl_Writer.Write failed")
            return None
    except Exception as exc:
        _set_reason(f"STEP write failed: {type(exc).__name__}: {exc}")
        return None
    return out_path

"""FormaLang v0.5 Parametric Bill of Materials (BOM), Mass Metrology, and Assembly Interference Checker."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from .eval import EvaluationReport
from .geometry import IndexedMesh, collect_meshes, validate_mesh

# Built-in physical material densities in g/cm^3 (1 g/cm^3 = 1000 kg/m^3)
MATERIAL_DENSITY_G_CM3: Dict[str, float] = {
    "default": 1.00,
    "oak": 0.72,
    "walnut": 0.64,
    "pine": 0.52,
    "plywood": 0.60,
    "aluminum": 2.70,
    "anodized_alu": 2.70,
    "steel": 7.85,
    "stainless": 7.93,
    "brass": 8.50,
    "copper": 8.96,
    "abs": 1.04,
    "pla": 1.24,
    "petg": 1.27,
    "nylon": 1.14,
    "glass": 2.50,
    "ceramic": 2.30,
    "concrete": 2.40,
    "fabric": 0.35,
    "leather": 0.86,
    "marble": 2.70,
}


def _density_for_slot(slot_name: str) -> float:
    key = (slot_name or "default").strip().lower()
    if key in MATERIAL_DENSITY_G_CM3:
        return MATERIAL_DENSITY_G_CM3[key]
    for k, v in MATERIAL_DENSITY_G_CM3.items():
        if k != "default" and k in key:
            return v
    return MATERIAL_DENSITY_G_CM3["default"]


def _mesh_primary_slot(mesh: IndexedMesh) -> str:
    if mesh.slot_names:
        return mesh.slot_names[0]
    return "default"


def slot_face_areas_m2(mesh: IndexedMesh) -> Dict[str, float]:
    """Surface area (m^2) per material slot, computed from face_slots."""
    out: Dict[str, float] = {}
    if len(mesh.slot_names) == 0 or len(mesh.face_slots) != len(mesh.indices) or len(mesh.indices) == 0:
        return out
    v = mesh.vertices.astype(np.float64)
    tri = mesh.indices.astype(np.int64)
    tri_areas = 0.5 * np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1)
    for s_idx, s_name in enumerate(mesh.slot_names):
        mask = mesh.face_slots == s_idx
        if np.any(mask):
            out[s_name] = out.get(s_name, 0.0) + float(np.sum(tri_areas[mask]))
    return out


def effective_density_g_cm3(mesh: IndexedMesh, overrides: Dict[str, float] | None = None) -> Tuple[float, str]:
    """Return (density g/cm^3, mass_model) for a part.

    Single-material parts are exact ("single_slot"). Parts whose faces carry several material slots (e.g. the
    result of a CSG union of a steel and a wood solid) no longer retain the per-material sub-volumes, so the
    density is estimated by weighting each slot's density by its share of boundary area
    ("area_weighted_slot_estimate"). Supply per-part overrides or model materials as separate parts for exact mass.
    """
    ov = {k.lower(): float(v) for k, v in (overrides or {}).items()}

    def dens(slot: str) -> float:
        return ov.get(slot.lower(), _density_for_slot(slot))

    if mesh.name and mesh.name.lower() in ov:
        return ov[mesh.name.lower()], "part_override"
    areas = slot_face_areas_m2(mesh)
    if len(areas) <= 1:
        slot = next(iter(areas)) if areas else _mesh_primary_slot(mesh)
        return dens(slot), "single_slot"
    total = sum(areas.values())
    if total <= 0.0:
        return dens(_mesh_primary_slot(mesh)), "single_slot"
    return sum(dens(sn) * a for sn, a in areas.items()) / total, "area_weighted_slot_estimate"


def generate_bom(
    report: EvaluationReport,
    density_overrides: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Generate a deterministic Bill of Materials (schema forma.bom/0.5) with volume, surface area, and mass."""
    meshes = collect_meshes(report.output)
    overrides = {k.lower(): float(v) for k, v in (density_overrides or {}).items()}
    items: List[Dict[str, Any]] = []
    total_vol_cm3 = 0.0
    total_area_cm2 = 0.0
    total_mass_g = 0.0
    all_watertight = True

    for idx, mesh in enumerate(meshes):
        topo = validate_mesh(mesh)
        bmin = np.asarray(topo.aabb_min, dtype=np.float64)
        bmax = np.asarray(topo.aabb_max, dtype=np.float64)
        dims_mm = (bmax - bmin) * 1000.0
        vol_cm3 = topo.signed_volume * 1e6
        area_cm2 = topo.surface_area * 1e4
        slot = _mesh_primary_slot(mesh)
        density, mass_model = effective_density_g_cm3(mesh, overrides)
        mass_g = vol_cm3 * density

        total_vol_cm3 += vol_cm3
        total_area_cm2 += area_cm2
        total_mass_g += mass_g
        if not topo.is_watertight:
            all_watertight = False

        # Per-slot surface area breakdown for multi-material transparency
        slot_areas_cm2 = {k: round(a * 1e4, 4) for k, a in slot_face_areas_m2(mesh).items()}

        items.append(
            {
                "part_index": idx,
                "name": mesh.name or f"part_{idx}",
                "stable_id": mesh.stable_id,
                "material_slot": slot,
                "slot_names": list(mesh.slot_names),
                "slot_areas_cm2": slot_areas_cm2,
                "density_g_cm3": round(density, 4),
                "dimensions_mm": [round(float(d), 3) for d in dims_mm],
                "volume_cm3": round(float(vol_cm3), 4),
                "surface_area_cm2": round(float(area_cm2), 4),
                "mass_g": round(float(mass_g), 3),
                "triangles": int(len(mesh.indices)),
                "watertight": bool(topo.is_watertight),
                "multi_slot_approximation": mass_model == "area_weighted_slot_estimate",
                "mass_model": mass_model,
            }
        )

    return {
        "schema": "forma.bom/0.5",
        "model_name": report.fir.model_name,
        "graph_hash": report.fir.graph_hash,
        "part_count": len(items),
        "all_watertight": all_watertight,
        "totals": {
            "volume_cm3": round(float(total_vol_cm3), 4),
            "surface_area_cm2": round(float(total_area_cm2), 4),
            "mass_g": round(float(total_mass_g), 3),
            "mass_kg": round(float(total_mass_g / 1000.0), 5),
        },
        "parts": items,
    }


def bom_to_csv(bom: Dict[str, Any]) -> str:
    """Serialize a forma.bom/0.5 dictionary to RFC-4180 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "part_index",
            "name",
            "material_slot",
            "density_g_cm3",
            "dim_x_mm",
            "dim_y_mm",
            "dim_z_mm",
            "volume_cm3",
            "surface_area_cm2",
            "mass_g",
            "triangles",
            "watertight",
        ]
    )
    for p in bom["parts"]:
        dx, dy, dz = p["dimensions_mm"]
        writer.writerow(
            [
                p["part_index"],
                p["name"],
                p["material_slot"],
                p["density_g_cm3"],
                dx,
                dy,
                dz,
                p["volume_cm3"],
                p["surface_area_cm2"],
                p["mass_g"],
                p["triangles"],
                p["watertight"],
            ]
        )
    return buf.getvalue()


def _aabb_signed_distance(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return signed separation distance (>0 separated, 0 touching, <0 overlapping depth) and per-axis overlap."""
    gap_ab = min_b - max_a
    gap_ba = min_a - max_b
    sep = np.maximum(gap_ab, gap_ba)  # > 0 on axes where separated, <= 0 where overlapping
    if np.any(sep > 0.0):
        pos = np.maximum(sep, 0.0)
        return float(np.linalg.norm(pos)), np.zeros(3, dtype=np.float64)
    # Overlapping on all 3 axes; penetration depth is min(-sep)
    overlap = -sep
    return -float(np.min(overlap)), overlap


def _try_make_manifold(mesh: IndexedMesh):
    """Convert an IndexedMesh to manifold3d.Manifold if available and valid, else return None."""
    try:
        import manifold3d as m3d  # type: ignore
    except ImportError:
        return None
    if len(mesh.vertices) == 0 or len(mesh.indices) == 0:
        return None
    mm = m3d.Mesh64(
        vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        tri_verts=np.ascontiguousarray(mesh.indices, dtype=np.uint32),
    )
    man = m3d.Manifold(mm)
    if man.status() != m3d.Error.NoError:
        return None
    return man


def check_assembly_interference(
    report: EvaluationReport,
    tolerance_mm: float = 0.01,
) -> Dict[str, Any]:
    """Check all pairs of parts in an assembly for collision/interference and minimum clearance.

    Uses AABB broadphase followed by exact Manifold narrowphase volume intersection when manifold3d
    is installed, eliminating false positives on hollow, curved, L-shaped, or rotated parts.
    """
    meshes = collect_meshes(report.output)
    tol_m = max(0.0, float(tolerance_mm)) * 1e-3
    bounds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    manifolds: List[Any] = []
    has_manifold = False
    for idx, m in enumerate(meshes):
        verts = m.vertices
        bounds.append((m.name or f"part_{idx}", verts.min(axis=0), verts.max(axis=0)))
        man = _try_make_manifold(m)
        manifolds.append(man)
        if man is not None:
            has_manifold = True

    # Minimum volume threshold (mm^3) scaled loosely from tolerance_mm
    vol_eps_mm3 = max(1e-4, (float(tolerance_mm) ** 3) * 0.5)

    interfering: List[Dict[str, Any]] = []
    touching: List[Dict[str, Any]] = []
    min_clearance_m = math.inf
    narrowphase_pairs = 0
    fallback_pairs = 0

    for i in range(len(bounds)):
        name_a, min_a, max_a = bounds[i]
        for j in range(i + 1, len(bounds)):
            name_b, min_b, max_b = bounds[j]
            dist_m, overlap_m = _aabb_signed_distance(min_a, max_a, min_b, max_b)
            if dist_m < min_clearance_m:
                min_clearance_m = dist_m
            if dist_m < -tol_m:
                ov_box_mm3 = float(overlap_m[0] * overlap_m[1] * overlap_m[2] * 1e9)
                ma, mb = manifolds[i], manifolds[j]
                if ma is not None and mb is not None:
                    narrowphase_pairs += 1
                    inter = ma ^ mb
                    inter_vol_mm3 = float(inter.volume() * 1e9) if not inter.is_empty() else 0.0
                    if inter_vol_mm3 <= vol_eps_mm3:
                        # AABBs overlapped, but exact solids do not intersect — no false positive!
                        if inter_vol_mm3 > 0.0:
                            touching.append(
                                {
                                    "part_a": name_a,
                                    "part_b": name_b,
                                    "clearance_mm": 0.0,
                                }
                            )
                        continue
                    interfering.append(
                        {
                            "part_a": name_a,
                            "part_b": name_b,
                            "penetration_mm": round(float(-dist_m * 1000.0), 4),
                            "overlap_box_mm3": round(ov_box_mm3, 3),
                            "intersection_volume_mm3": round(inter_vol_mm3, 4),
                        }
                    )
                else:
                    fallback_pairs += 1
                    interfering.append(
                        {
                            "part_a": name_a,
                            "part_b": name_b,
                            "penetration_mm": round(float(-dist_m * 1000.0), 4),
                            "overlap_box_mm3": round(ov_box_mm3, 3),
                        }
                    )
            elif abs(dist_m) <= tol_m:
                touching.append({"part_a": name_a, "part_b": name_b, "clearance_mm": round(float(dist_m * 1000.0), 4)})

    if fallback_pairs > 0 and narrowphase_pairs > 0:
        method = "hybrid_manifold_aabb"
    elif fallback_pairs > 0:
        method = "aabb_broadphase"
    elif has_manifold:
        method = "narrowphase_manifold"
    else:
        method = "aabb_broadphase"

    return {
        "schema": "forma.interference/0.5",
        "check_method": method,
        "aabb_fallback_pairs": fallback_pairs,
        "narrowphase_pairs": narrowphase_pairs,
        "model_name": report.fir.model_name,
        "part_count": len(bounds),
        "pairs_checked": len(bounds) * (len(bounds) - 1) // 2,
        "tolerance_mm": float(tolerance_mm),
        "status": "INTERFERENCE" if interfering else "PASS",
        "interfering_count": len(interfering),
        "touching_count": len(touching),
        "min_clearance_mm": None if min_clearance_m == math.inf else round(float(min_clearance_m * 1000.0), 4),
        "interfering_pairs": interfering,
        "touching_pairs": touching,
    }

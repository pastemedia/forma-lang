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
        density = overrides.get(slot.lower(), _density_for_slot(slot))
        mass_g = vol_cm3 * density

        total_vol_cm3 += vol_cm3
        total_area_cm2 += area_cm2
        total_mass_g += mass_g
        if not topo.is_watertight:
            all_watertight = False

        items.append(
            {
                "part_index": idx,
                "name": mesh.name or f"part_{idx}",
                "stable_id": mesh.stable_id,
                "material_slot": slot,
                "density_g_cm3": round(density, 4),
                "dimensions_mm": [round(float(d), 3) for d in dims_mm],
                "volume_cm3": round(float(vol_cm3), 4),
                "surface_area_cm2": round(float(area_cm2), 4),
                "mass_g": round(float(mass_g), 3),
                "triangles": int(len(mesh.indices)),
                "watertight": bool(topo.is_watertight),
                "multi_slot_approximation": bool(len(set(mesh.slot_names)) > 1),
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


def check_assembly_interference(
    report: EvaluationReport,
    tolerance_mm: float = 0.01,
) -> Dict[str, Any]:
    """Check all pairs of parts in an assembly for AABB overlap/interference and minimum clearance."""
    meshes = collect_meshes(report.output)
    tol_m = max(0.0, float(tolerance_mm)) * 1e-3
    bounds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for idx, m in enumerate(meshes):
        verts = m.vertices
        bounds.append((m.name or f"part_{idx}", verts.min(axis=0), verts.max(axis=0)))

    interfering: List[Dict[str, Any]] = []
    touching: List[Dict[str, Any]] = []
    min_clearance_m = math.inf

    for i in range(len(bounds)):
        name_a, min_a, max_a = bounds[i]
        for j in range(i + 1, len(bounds)):
            name_b, min_b, max_b = bounds[j]
            dist_m, overlap_m = _aabb_signed_distance(min_a, max_a, min_b, max_b)
            if dist_m < min_clearance_m:
                min_clearance_m = dist_m
            if dist_m < -tol_m:
                ov_vol_mm3 = float(overlap_m[0] * overlap_m[1] * overlap_m[2] * 1e9)
                interfering.append(
                    {
                        "part_a": name_a,
                        "part_b": name_b,
                        "penetration_mm": round(float(-dist_m * 1000.0), 4),
                        "overlap_box_mm3": round(ov_vol_mm3, 3),
                    }
                )
            elif abs(dist_m) <= tol_m:
                touching.append({"part_a": name_a, "part_b": name_b, "clearance_mm": round(float(dist_m * 1000.0), 4)})

    return {
        "schema": "forma.interference/0.5",
        "check_method": "aabb_broadphase",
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

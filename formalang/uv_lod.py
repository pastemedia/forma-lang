"""FormaLang Grain-Aligned UV Unwrapping & Multi-Level LOD Chain Builder (FormaUV / FormaLOD).

Provides deterministic triplanar/grain-aligned UV projection (aligning wood grain along the
longest furniture axis, or directional flow along user-specified axes), UV quality diagnostics,
and error-bounded multi-level LOD chain generation with explicit Hausdorff-proxy error bounds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .geometry import IndexedMesh, simplify_mesh


def unwrap_grain_aligned_box_uvs(
    mesh: IndexedMesh,
    grain_axis: str = "auto",
    tile_size_m: float = 0.5,
) -> IndexedMesh:
    """Assign deterministic grain-aligned triplanar box-projected face-corner UVs (T, 3, 2).

    With grain_axis='auto', aligns the U coordinate along the mesh's longest bounding-box axis
    so wood grain, brushed metal, or fabric weave naturally follows rails, legs, and tabletops.
    """
    out = mesh.copy()
    if len(out.vertices) == 0 or len(out.indices) == 0:
        out.corner_uvs = np.zeros((0, 3, 2), dtype=np.float32)
        return out

    v = out.vertices.astype(np.float64)
    tris = out.indices.astype(np.int64)
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    span = bmax - bmin

    axis_map = {"x": 0, "y": 1, "z": 2}
    if grain_axis.lower() in axis_map:
        primary = axis_map[grain_axis.lower()]
    else:
        primary = int(np.argmax(span))

    inv_tile = 1.0 / max(float(tile_size_m), 1e-6)
    p0 = v[tris[:, 0]]
    p1 = v[tris[:, 1]]
    p2 = v[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    abs_n = np.abs(fn)
    dom = np.argmax(abs_n, axis=1)  # 0=X-face, 1=Y-face, 2=Z-face

    # Local coordinates relative to bmin for clean tiling from 0
    corners = np.stack((p0 - bmin, p1 - bmin, p2 - bmin), axis=1)  # (T, 3, 3)
    uvs = np.zeros((len(tris), 3, 2), dtype=np.float32)

    for face_axis in (0, 1, 2):
        mask = dom == face_axis
        if not np.any(mask):
            continue
        other = [a for a in (0, 1, 2) if a != face_axis]
        # Prefer primary grain axis as U whenever it lies in the face plane
        if primary in other:
            u_ax = primary
            v_ax = other[0] if other[1] == primary else other[1]
        else:
            u_ax, v_ax = other[0], other[1]
        uvs[mask, :, 0] = (corners[mask, :, u_ax] * inv_tile).astype(np.float32)
        uvs[mask, :, 1] = (corners[mask, :, v_ax] * inv_tile).astype(np.float32)

    out.corner_uvs = uvs
    return out


def uv_diagnostics(mesh: IndexedMesh) -> Dict[str, Any]:
    """Validate face-corner UV coordinates for finiteness, degeneracy, and span."""
    if mesh.corner_uvs is None or len(mesh.corner_uvs) == 0:
        return {"has_uvs": False, "all_finite": True, "degenerate_uv_tris": 0, "uv_span": [0.0, 0.0]}
    uv = np.asarray(mesh.corner_uvs, dtype=np.float64)
    all_finite = bool(np.all(np.isfinite(uv)))
    if not all_finite:
        return {"has_uvs": True, "all_finite": False, "degenerate_uv_tris": len(uv), "uv_span": [0.0, 0.0]}

    e1 = uv[:, 1, :] - uv[:, 0, :]
    e2 = uv[:, 2, :] - uv[:, 0, :]
    area2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    degen = int(np.sum(area2 < 1e-12))
    flat = uv.reshape(-1, 2)
    span = (flat.max(axis=0) - flat.min(axis=0)).tolist()
    return {
        "has_uvs": True,
        "all_finite": True,
        "triangle_count": int(len(uv)),
        "degenerate_uv_tris": degen,
        "uv_span": [round(float(span[0]), 4), round(float(span[1]), 4)],
    }


def build_lod_chain(
    mesh: IndexedMesh,
    ratios: Sequence[float] = (1.0, 0.5, 0.25),
) -> List[Dict[str, Any]]:
    """Build a multi-level LOD chain with triangle counts and explicit geometric error bounds."""
    base_tris = len(mesh.indices)
    chain: List[Dict[str, Any]] = []
    for idx, ratio in enumerate(ratios):
        r = max(0.05, min(1.0, float(ratio)))
        if r >= 0.999 or base_tris <= 16:
            lod_mesh = mesh.copy()
            lod_mesh.lod_error_m = 0.0
        else:
            lod_mesh = simplify_mesh(mesh, target_ratio=r)
        chain.append(
            {
                "level": idx,
                "target_ratio": round(r, 3),
                "triangles": int(len(lod_mesh.indices)),
                "vertices": int(len(lod_mesh.vertices)),
                "error_bound_m": round(float(lod_mesh.lod_error_m or 0.0), 6),
                "mesh": lod_mesh,
            }
        )
    return chain

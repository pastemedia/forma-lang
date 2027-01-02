"""FormaLang Implicit / SDF Organic Geometry Kernel (FormaImplicit).

Provides composable Signed Distance Field (SDF) primitives, smooth polynomial blending (smin),
Boolean ops, mirroring, spline-tube SDFs, and a guaranteed-watertight Kuhn 6-tetrahedra
Marching Tetrahedra isosurface extractor with strict voxel budget enforcement.

Designed for organic anatomy blending (persons, animals, birds, fish), soft forms, and
sculpt-like modeling while preserving canonical right-handed Z-up SI metre conventions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .diagnostics import GeometryError, ResourceLimitError
from .geometry import IndexedMesh

MAX_SDF_VOXELS = 2_500_000  # Preflight memory/time guard

SDFFunc = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SDFNode:
    """Immutable composable Signed Distance Field node with conservative AABB."""

    fn: SDFFunc
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]
    name: str = "sdf"
    slot: str = "default"

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate signed distance (<0 inside, 0 surface, >0 outside) for shape (N, 3) points."""
        out = self.fn(pts)
        if out.shape != (pts.shape[0],):
            raise GeometryError("E3401", f"SDF '{self.name}' returned invalid shape {out.shape}")
        return out


def _expand_box(
    bmin: Tuple[float, float, float], bmax: Tuple[float, float, float], pad: float
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    return (
        (bmin[0] - pad, bmin[1] - pad, bmin[2] - pad),
        (bmax[0] + pad, bmax[1] + pad, bmax[2] + pad),
    )


def _union_box(a: SDFNode, b: SDFNode, pad: float = 0.0) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    bmin = (
        min(a.aabb_min[0], b.aabb_min[0]) - pad,
        min(a.aabb_min[1], b.aabb_min[1]) - pad,
        min(a.aabb_min[2], b.aabb_min[2]) - pad,
    )
    bmax = (
        max(a.aabb_max[0], b.aabb_max[0]) + pad,
        max(a.aabb_max[1], b.aabb_max[1]) + pad,
        max(a.aabb_max[2], b.aabb_max[2]) + pad,
    )
    return bmin, bmax


# --- SDF Primitives (all inputs in metres, right-handed Z-up) ---

def sdf_sphere(
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radius: float = 0.1,
    slot: str = "default",
    name: str = "sdf_sphere",
) -> SDFNode:
    if not math.isfinite(radius) or radius <= 0.0:
        raise GeometryError("E3402", f"sdf_sphere radius must be finite and > 0, got {radius}")
    c = np.asarray(center, dtype=np.float64)
    r = float(radius)

    def _fn(pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts - c, axis=1) - r

    return SDFNode(
        fn=_fn,
        aabb_min=(float(c[0] - r), float(c[1] - r), float(c[2] - r)),
        aabb_max=(float(c[0] + r), float(c[1] + r), float(c[2] + r)),
        name=name,
        slot=slot,
    )


def sdf_ellipsoid(
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radii: Sequence[float] = (0.1, 0.1, 0.1),
    slot: str = "default",
    name: str = "sdf_ellipsoid",
) -> SDFNode:
    c = np.asarray(center, dtype=np.float64)
    rad = np.asarray(radii, dtype=np.float64)
    if rad.shape != (3,) or not np.all(np.isfinite(rad)) or np.any(rad <= 0.0):
        raise GeometryError("E3403", f"sdf_ellipsoid radii must be 3 positive finite values, got {radii}")

    def _fn(pts: np.ndarray) -> np.ndarray:
        p = pts - c
        k0 = np.linalg.norm(p / rad, axis=1)
        k1 = np.linalg.norm(p / (rad * rad), axis=1)
        safe_k1 = np.where(k1 > 1e-12, k1, 1.0)
        return np.where(k1 > 1e-12, k0 * (k0 - 1.0) / safe_k1, -float(np.min(rad)))

    return SDFNode(
        fn=_fn,
        aabb_min=(float(c[0] - rad[0]), float(c[1] - rad[1]), float(c[2] - rad[2])),
        aabb_max=(float(c[0] + rad[0]), float(c[1] + rad[1]), float(c[2] + rad[2])),
        name=name,
        slot=slot,
    )


def sdf_capsule(
    p0: Sequence[float],
    p1: Sequence[float],
    r0: float,
    r1: Optional[float] = None,
    slot: str = "default",
    name: str = "sdf_capsule",
) -> SDFNode:
    """Tapered round cone / capsule between p0 (radius r0) and p1 (radius r1)."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    ra = float(r0)
    rb = float(r0 if r1 is None else r1)
    if ra <= 0.0 or rb <= 0.0 or not (math.isfinite(ra) and math.isfinite(rb)):
        raise GeometryError("E3404", "sdf_capsule radii must be finite and > 0")

    ba = b - a
    ba_dot = float(np.dot(ba, ba))

    def _fn(pts: np.ndarray) -> np.ndarray:
        pa = pts - a
        if ba_dot <= 1e-18:
            return np.linalg.norm(pa, axis=1) - max(ra, rb)
        h = np.clip((pa @ ba) / ba_dot, 0.0, 1.0)
        proj = pa - h[:, None] * ba[None, :]
        r_h = ra + (rb - ra) * h
        return np.linalg.norm(proj, axis=1) - r_h

    rmax = max(ra, rb)
    bmin = (float(min(a[0], b[0]) - rmax), float(min(a[1], b[1]) - rmax), float(min(a[2], b[2]) - rmax))
    bmax = (float(max(a[0], b[0]) + rmax), float(max(a[1], b[1]) + rmax), float(max(a[2], b[2]) + rmax))
    return SDFNode(fn=_fn, aabb_min=bmin, aabb_max=bmax, name=name, slot=slot)


def sdf_box(
    center: Sequence[float] = (0.0, 0.0, 0.0),
    size: Sequence[float] = (0.2, 0.2, 0.2),
    round_radius: float = 0.0,
    slot: str = "default",
    name: str = "sdf_box",
) -> SDFNode:
    c = np.asarray(center, dtype=np.float64)
    s = np.asarray(size, dtype=np.float64)
    if s.shape != (3,) or np.any(s <= 0.0):
        raise GeometryError("E3405", "sdf_box size must be 3 positive finite values")
    rr = max(0.0, min(float(round_radius), float(np.min(s)) * 0.49))
    half = s * 0.5 - rr

    def _fn(pts: np.ndarray) -> np.ndarray:
        q = np.abs(pts - c) - half
        out_dist = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        in_dist = np.minimum(np.max(q, axis=1), 0.0)
        return out_dist + in_dist - rr

    bmin = (float(c[0] - s[0] * 0.5), float(c[1] - s[1] * 0.5), float(c[2] - s[2] * 0.5))
    bmax = (float(c[0] + s[0] * 0.5), float(c[1] + s[1] * 0.5), float(c[2] + s[2] * 0.5))
    return SDFNode(fn=_fn, aabb_min=bmin, aabb_max=bmax, name=name, slot=slot)


def sdf_tube(
    points: Sequence[Sequence[float]],
    radii: Sequence[float],
    smooth_k: float = 0.0,
    slot: str = "default",
    name: str = "sdf_tube",
) -> SDFNode:
    """Organic radius-varying polyline/spline tube constructed from smoothly blended capsules."""
    if len(points) < 2 or len(points) != len(radii):
        raise GeometryError("E3406", "sdf_tube requires >=2 points matching len(radii)")
    node = sdf_capsule(points[0], points[1], radii[0], radii[1], slot=slot, name=f"{name}_0")
    for i in range(1, len(points) - 1):
        seg = sdf_capsule(points[i], points[i + 1], radii[i], radii[i + 1], slot=slot, name=f"{name}_{i}")
        node = sdf_smooth_union(node, seg, smooth_k, slot=slot) if smooth_k > 0.0 else sdf_union(node, seg, slot=slot)
    return SDFNode(fn=node.fn, aabb_min=node.aabb_min, aabb_max=node.aabb_max, name=name, slot=slot)


# --- SDF Combinators & Transforms ---

def sdf_union(a: SDFNode, b: SDFNode, slot: Optional[str] = None) -> SDFNode:
    bmin, bmax = _union_box(a, b)
    return SDFNode(fn=lambda pts: np.minimum(a.fn(pts), b.fn(pts)), aabb_min=bmin, aabb_max=bmax, name=f"union({a.name},{b.name})", slot=slot or a.slot)


def sdf_smooth_union(a: SDFNode, b: SDFNode, k: float = 0.02, slot: Optional[str] = None) -> SDFNode:
    """Polynomial smooth minimum (smin) for organic muscle, joint, and creature blending."""
    kv = max(0.0, float(k))
    if kv <= 1e-12:
        return sdf_union(a, b, slot=slot)
    bmin, bmax = _union_box(a, b, pad=kv * 0.5)

    def _fn(pts: np.ndarray) -> np.ndarray:
        da = a.fn(pts)
        db = b.fn(pts)
        h = np.maximum(kv - np.abs(da - db), 0.0) / kv
        return np.minimum(da, db) - h * h * kv * 0.25

    return SDFNode(fn=_fn, aabb_min=bmin, aabb_max=bmax, name=f"smin({a.name},{b.name})", slot=slot or a.slot)


def sdf_subtract(a: SDFNode, b: SDFNode, k: float = 0.0, slot: Optional[str] = None) -> SDFNode:
    kv = max(0.0, float(k))

    def _fn(pts: np.ndarray) -> np.ndarray:
        da = a.fn(pts)
        db = b.fn(pts)
        if kv <= 1e-12:
            return np.maximum(da, -db)
        h = np.clip(0.5 - 0.5 * (da + db) / kv, 0.0, 1.0)
        return da * (1.0 - h) + (-db) * h + kv * h * (1.0 - h)

    return SDFNode(fn=_fn, aabb_min=a.aabb_min, aabb_max=a.aabb_max, name=f"sub({a.name},{b.name})", slot=slot or a.slot)


def sdf_intersect(a: SDFNode, b: SDFNode, slot: Optional[str] = None) -> SDFNode:
    bmin = (max(a.aabb_min[0], b.aabb_min[0]), max(a.aabb_min[1], b.aabb_min[1]), max(a.aabb_min[2], b.aabb_min[2]))
    bmax = (min(a.aabb_max[0], b.aabb_max[0]), min(a.aabb_max[1], b.aabb_max[1]), min(a.aabb_max[2], b.aabb_max[2]))
    return SDFNode(fn=lambda pts: np.maximum(a.fn(pts), b.fn(pts)), aabb_min=bmin, aabb_max=bmax, name=f"inter({a.name},{b.name})", slot=slot or a.slot)


def sdf_mirror_x(a: SDFNode, slot: Optional[str] = None) -> SDFNode:
    """Symmetric mirror across the YZ plane (X=0), ideal for bilateral animal/bird/human/vehicle anatomy."""
    def _fn(pts: np.ndarray) -> np.ndarray:
        mp = pts.copy()
        mp[:, 0] = np.abs(mp[:, 0])
        return a.fn(mp)

    maxx = max(abs(a.aabb_min[0]), abs(a.aabb_max[0]))
    return SDFNode(
        fn=_fn,
        aabb_min=(-maxx, a.aabb_min[1], a.aabb_min[2]),
        aabb_max=(maxx, a.aabb_max[1], a.aabb_max[2]),
        name=f"mirror_x({a.name})",
        slot=slot or a.slot,
    )


# --- Watertight Kuhn 6-Tetrahedra Marching Tetrahedra Extractor ---

# 6 tetrahedra decomposing the unit cube [0,1]^3 along main diagonal (0 -> 7).
# Corner bitmask: idx = (x<<0) | (y<<1) | (z<<2)
_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],  # 0
        [1, 0, 0],  # 1
        [0, 1, 0],  # 2
        [1, 1, 0],  # 3
        [0, 0, 1],  # 4
        [1, 0, 1],  # 5
        [0, 1, 1],  # 6
        [1, 1, 1],  # 7
    ],
    dtype=np.int32,
)

_KUHN_TETS = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
    (0, 2, 6, 7),
    (0, 2, 3, 7),
)


def compute_sdf_normals(node: SDFNode, verts: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference analytical gradient normals for smooth organic shading."""
    n = len(verts)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    grad = np.zeros((n, 3), dtype=np.float64)
    for axis in range(3):
        p_pos = verts.copy()
        p_neg = verts.copy()
        p_pos[:, axis] += eps
        p_neg[:, axis] -= eps
        grad[:, axis] = node.evaluate(p_pos) - node.evaluate(p_neg)
    norms = np.linalg.norm(grad, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = grad / safe
    out[norms[:, 0] <= 1e-12] = np.array([0.0, 0.0, 1.0])
    return out


def extract_sdf_mesh(
    node: SDFNode,
    resolution: int = 32,
    padding_voxels: int = 2,
    iso: float = 0.0,
    max_voxels: int = MAX_SDF_VOXELS,
    name: Optional[str] = None,
) -> IndexedMesh:
    """Extract a guaranteed-watertight, outward-oriented triangle mesh from an SDFNode.

    Uses conformal Kuhn 6-tetrahedra Marching Tetrahedra with exact edge-key vertex welding,
    central-difference SDF gradient normals, and strict preflight voxel budget checks.
    """
    res = int(resolution)
    if res < 4:
        raise GeometryError("E3410", f"SDF resolution must be >= 4, got {res}")

    bmin = np.asarray(node.aabb_min, dtype=np.float64)
    bmax = np.asarray(node.aabb_max, dtype=np.float64)
    span = np.maximum(bmax - bmin, 1e-6)
    voxel = float(np.max(span)) / float(res)
    pad = voxel * float(max(2, padding_voxels))
    gmin = bmin - pad
    gmax = bmax + pad
    dims = np.ceil((gmax - gmin) / voxel).astype(np.int32) + 1
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    total_voxels = nx * ny * nz
    if total_voxels > max_voxels:
        raise ResourceLimitError(
            "E6020",
            f"SDF grid ({nx}x{ny}x{nz} = {total_voxels:,} voxels) exceeds budget ({max_voxels:,})",
            operation="sdf_extract",
        )

    xs = gmin[0] + np.arange(nx, dtype=np.float64) * voxel
    ys = gmin[1] + np.arange(ny, dtype=np.float64) * voxel
    zs = gmin[2] + np.arange(nz, dtype=np.float64) * voxel
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    field = (node.evaluate(pts) - float(iso)).reshape((nx, ny, nz))

    # Avoid exact zeros on grid vertices so every edge crossing is strictly unambiguous
    eps_zero = 1e-12 * max(voxel, 1.0)
    field = np.where(np.abs(field) < eps_zero, eps_zero, field)

    # Identify active cells (cells where not all 8 corners share the same sign)
    c_vals = [
        field[cx : nx - 1 + cx, cy : ny - 1 + cy, cz : nz - 1 + cz]
        for cx, cy, cz in _CUBE_CORNERS
    ]
    c_stack = np.stack(c_vals, axis=-1)  # (nx-1, ny-1, nz-1, 8)
    inside = c_stack < 0.0
    any_in = np.any(inside, axis=-1)
    any_out = np.any(~inside, axis=-1)
    active = np.argwhere(any_in & any_out)

    if len(active) == 0:
        return IndexedMesh(
            vertices=np.zeros((0, 3), dtype=np.float64),
            indices=np.zeros((0, 3), dtype=np.uint32),
            face_slots=np.zeros((0,), dtype=np.int32),
            slot_names=[node.slot],
            representation="EmptySolid",
            name=name or node.name,
        )

    # Flatten grid vertex index helper
    def _vidx(ix: int, iy: int, iz: int) -> int:
        return (ix * ny + iy) * nz + iz

    vert_map: dict[Tuple[int, int], int] = {}
    verts: List[List[float]] = []
    tris: List[Tuple[int, int, int]] = []

    def _edge_vert(ia: int, ib: int, pa: np.ndarray, pb: np.ndarray, va: float, vb: float) -> int:
        key = (ia, ib) if ia < ib else (ib, ia)
        existing = vert_map.get(key)
        if existing is not None:
            return existing
        denom = vb - va
        t = 0.5 if abs(denom) < 1e-18 else (-va / denom)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        p = pa + t * (pb - pa)
        vid = len(verts)
        verts.append([float(p[0]), float(p[1]), float(p[2])])
        vert_map[key] = vid
        return vid

    def _emit_oriented(v0: int, v1: int, v2: int, out_dir: np.ndarray) -> None:
        if v0 == v1 or v1 == v2 or v2 == v0:
            return
        p0 = np.asarray(verts[v0], dtype=np.float64)
        p1 = np.asarray(verts[v1], dtype=np.float64)
        p2 = np.asarray(verts[v2], dtype=np.float64)
        n = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(n, out_dir)) >= 0.0:
            tris.append((v0, v1, v2))
        else:
            tris.append((v0, v2, v1))

    for cx, cy, cz in active:
        ix, iy, iz = int(cx), int(cy), int(cz)
        c_ids = [_vidx(ix + int(dx), iy + int(dy), iz + int(dz)) for dx, dy, dz in _CUBE_CORNERS]
        c_pts = [
            np.array([xs[ix + int(dx)], ys[iy + int(dy)], zs[iz + int(dz)]], dtype=np.float64)
            for dx, dy, dz in _CUBE_CORNERS
        ]
        c_f = c_stack[ix, iy, iz]

        for tet in _KUHN_TETS:
            t_in = [k for k in tet if c_f[k] < 0.0]
            t_out = [k for k in tet if c_f[k] >= 0.0]
            ni = len(t_in)
            if ni == 0 or ni == 4:
                continue

            if ni == 1:
                a = t_in[0]
                b, c, d = t_out
                va = _edge_vert(c_ids[a], c_ids[b], c_pts[a], c_pts[b], float(c_f[a]), float(c_f[b]))
                vb = _edge_vert(c_ids[a], c_ids[c], c_pts[a], c_pts[c], float(c_f[a]), float(c_f[c]))
                vc = _edge_vert(c_ids[a], c_ids[d], c_pts[a], c_pts[d], float(c_f[a]), float(c_f[d]))
                # Outward points from inside corner toward outside centroid
                out_dir = (c_pts[b] + c_pts[c] + c_pts[d]) / 3.0 - c_pts[a]
                _emit_oriented(va, vb, vc, out_dir)
            elif ni == 3:
                a = t_out[0]
                b, c, d = t_in
                va = _edge_vert(c_ids[a], c_ids[b], c_pts[a], c_pts[b], float(c_f[a]), float(c_f[b]))
                vb = _edge_vert(c_ids[a], c_ids[c], c_pts[a], c_pts[c], float(c_f[a]), float(c_f[c]))
                vc = _edge_vert(c_ids[a], c_ids[d], c_pts[a], c_pts[d], float(c_f[a]), float(c_f[d]))
                # Outward points from inside centroid toward outside corner
                out_dir = c_pts[a] - (c_pts[b] + c_pts[c] + c_pts[d]) / 3.0
                _emit_oriented(va, vb, vc, out_dir)
            else:  # ni == 2
                i0, i1 = t_in
                o0, o1 = t_out
                e00 = _edge_vert(c_ids[i0], c_ids[o0], c_pts[i0], c_pts[o0], float(c_f[i0]), float(c_f[o0]))
                e01 = _edge_vert(c_ids[i0], c_ids[o1], c_pts[i0], c_pts[o1], float(c_f[i0]), float(c_f[o1]))
                e11 = _edge_vert(c_ids[i1], c_ids[o1], c_pts[i1], c_pts[o1], float(c_f[i1]), float(c_f[o1]))
                e10 = _edge_vert(c_ids[i1], c_ids[o0], c_pts[i1], c_pts[o0], float(c_f[i1]), float(c_f[o0]))
                out_dir = (c_pts[o0] + c_pts[o1]) * 0.5 - (c_pts[i0] + c_pts[i1]) * 0.5
                _emit_oriented(e00, e01, e11, out_dir)
                _emit_oriented(e00, e11, e10, out_dir)

    verts_arr = np.asarray(verts, dtype=np.float64)
    idx_arr = np.asarray(tris, dtype=np.uint32)
    fslots = np.zeros((len(idx_arr),), dtype=np.int32)
    return IndexedMesh(
        vertices=verts_arr,
        indices=idx_arr,
        face_slots=fslots,
        slot_names=[node.slot],
        representation="MeshSolid",
        name=name or node.name,
    )

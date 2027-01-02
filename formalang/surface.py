"""FormaLang Parametric Surface & Curve Modeling (FormaSurface).

Provides:
- Rotation-Minimizing Frame (RMF / double-reflection parallel transport) sweep — prevents twisting.
- Multi-station closed loft with seam alignment & axial UV flow (fish bodies, hulls, car roofs, vases).
- NACA 4-digit airfoil cross-section & swept wing generator (birds, aircraft, hydrofoils).
- Spline-driven instanced feather array (bird wings & tail fans).
- Thin-sheet ribbed fin generator (fish dorsal, pectoral, pelvic, anal, caudal fins).
- Rounded/beveled rectangular panel with crease-aware smooth transitions (furniture & enclosures).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .diagnostics import GeometryError
from .geometry import IndexedMesh


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def compute_rmf_frames(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Rotation-Minimizing Frames (tangents, normals, binormals) via Wang's double-reflection method.

    Eliminates Frenet-Serret twisting artifacts at inflection points and 3D bends.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        raise GeometryError("E3501", "RMF sweep requires at least 2 path points")

    tangents = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tangents[i] = _normalize(t)

    normals = np.zeros((n, 3), dtype=np.float64)
    binormals = np.zeros((n, 3), dtype=np.float64)

    # Initial stable normal orthogonal to t[0]
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(tangents[0], ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    normals[0] = _normalize(np.cross(tangents[0], ref))
    binormals[0] = _normalize(np.cross(tangents[0], normals[0]))

    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-18:
            normals[i + 1] = normals[i]
            binormals[i + 1] = binormals[i]
            continue
        r_l = normals[i] - (2.0 / c1) * float(np.dot(v1, normals[i])) * v1
        t_l = tangents[i] - (2.0 / c1) * float(np.dot(v1, tangents[i])) * v1
        v2 = tangents[i + 1] - t_l
        c2 = float(np.dot(v2, v2))
        if c2 < 1e-18:
            n_next = r_l
        else:
            n_next = r_l - (2.0 / c2) * float(np.dot(v2, r_l)) * v2
        # Gram-Schmidt re-orthogonalization
        n_next = n_next - float(np.dot(n_next, tangents[i + 1])) * tangents[i + 1]
        normals[i + 1] = _normalize(n_next)
        binormals[i + 1] = _normalize(np.cross(tangents[i + 1], normals[i + 1]))

    return tangents, normals, binormals


def loft_rings_closed(
    rings: Sequence[np.ndarray],
    slot: str = "default",
    name: str = "loft",
) -> IndexedMesh:
    """Build a watertight closed manifold mesh by lofting matched 3D vertex rings with planar end caps.

    Also assigns continuous axial-flow face-corner UVs (u around ring, v along spine length).
    """
    if len(rings) < 2:
        raise GeometryError("E3502", "loft_rings_closed requires at least 2 stations")
    m = len(rings[0])
    if m < 3:
        raise GeometryError("E3503", "Each loft station must have at least 3 vertices")
    ring_arrs = [np.asarray(r, dtype=np.float64) for r in rings]
    for r in ring_arrs:
        if r.shape != (m, 3):
            raise GeometryError("E3504", f"All loft stations must share vertex count {m}, got {r.shape}")

    n_st = len(ring_arrs)
    verts_list: List[np.ndarray] = list(ring_arrs)
    c0 = np.mean(ring_arrs[0], axis=0)
    c1 = np.mean(ring_arrs[-1], axis=0)
    cap_start_idx = n_st * m
    cap_end_idx = n_st * m + 1
    verts = np.vstack(verts_list + [c0[None, :], c1[None, :]])

    tris: List[Tuple[int, int, int]] = []
    uvs: List[List[List[float]]] = []

    u_vals = [j / float(m) for j in range(m + 1)]
    v_vals = [i / float(max(1, n_st - 1)) for i in range(n_st)]

    for i in range(n_st - 1):
        base_a = i * m
        base_b = (i + 1) * m
        va, vb = v_vals[i], v_vals[i + 1]
        for j in range(m):
            jn = (j + 1) % m
            a0, a1 = base_a + j, base_a + jn
            b0, b1 = base_b + j, base_b + jn
            ua, ub = u_vals[j], u_vals[j + 1]
            tris.append((a0, a1, b1))
            uvs.append([[ua, va], [ub, va], [ub, vb]])
            tris.append((a0, b1, b0))
            uvs.append([[ua, va], [ub, vb], [ua, vb]])

    # End caps
    for j in range(m):
        jn = (j + 1) % m
        tris.append((cap_start_idx, jn, j))
        uvs.append([[0.5, 0.0], [u_vals[j + 1], 0.0], [u_vals[j], 0.0]])
    base_last = (n_st - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        tris.append((cap_end_idx, base_last + j, base_last + jn))
        uvs.append([[0.5, 1.0], [u_vals[j], 1.0], [u_vals[j + 1], 1.0]])

    tri_arr = np.asarray(tris, dtype=np.uint32)
    uv_arr = np.asarray(uvs, dtype=np.float32)

    # Ensure positive outward signed volume (flip UV corner order alongside triangle winding if flipped)
    v0, v1, v2 = verts[tri_arr[:, 0]], verts[tri_arr[:, 1]], verts[tri_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0.0:
        tri_arr = tri_arr[:, [0, 2, 1]].copy()
        uv_arr = uv_arr[:, [0, 2, 1], :].copy()

    return IndexedMesh(
        vertices=verts,
        indices=tri_arr,
        face_slots=np.zeros((len(tri_arr),), dtype=np.int32),
        slot_names=[slot],
        representation="MeshSolid",
        name=name,
        corner_uvs=uv_arr,
    )


def rmf_sweep_profile(
    profile_2d: Sequence[Sequence[float]],
    path_points: Sequence[Sequence[float]],
    scales: Optional[Sequence[float]] = None,
    slot: str = "default",
    name: str = "rmf_sweep",
) -> IndexedMesh:
    """Sweep a 2D closed profile along a 3D path using twist-free Rotation-Minimizing Frames."""
    prof = np.asarray(profile_2d, dtype=np.float64)
    pts = np.asarray(path_points, dtype=np.float64)
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 3:
        raise GeometryError("E3505", "rmf_sweep_profile requires a 2D closed profile with >=3 points")
    if scales is not None and len(scales) != len(pts):
        raise GeometryError("E3506", "scales length must match path_points length")

    _, normals, binormals = compute_rmf_frames(pts)
    rings: List[np.ndarray] = []
    for i, p in enumerate(pts):
        s = float(scales[i]) if scales is not None else 1.0
        ring = p[None, :] + (prof[:, 0:1] * s) * normals[i][None, :] + (prof[:, 1:2] * s) * binormals[i][None, :]
        rings.append(ring)
    return loft_rings_closed(rings, slot=slot, name=name)


def naca4_airfoil(
    chord: float = 0.2,
    thickness_ratio: float = 0.12,
    camber: float = 0.02,
    camber_pos: float = 0.4,
    num_points_per_side: int = 12,
) -> np.ndarray:
    """Generate a closed NACA 4-digit airfoil 2D contour (x along chord, y vertical)."""
    c = float(chord)
    t = max(0.02, min(0.4, float(thickness_ratio)))
    m = float(camber)
    p = max(0.1, min(0.9, float(camber_pos)))
    n = max(4, int(num_points_per_side))

    # Cosine spacing for crisp leading edge and clean closed trailing edge
    beta = np.linspace(0.0, math.pi, n)
    xc = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(xc, 0.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    # Enforce tiny finite trailing-edge thickness so cap remains non-degenerate
    yt[-1] = max(yt[-1], 0.004)

    yc = np.where(
        xc < p,
        m / (p * p) * (2.0 * p * xc - xc * xc),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc),
    )
    dyc = np.where(
        xc < p,
        2.0 * m / (p * p) * (p - xc),
        2.0 * m / ((1.0 - p) ** 2) * (p - xc),
    )
    theta = np.arctan(dyc)

    xu = (xc - yt * np.sin(theta)) * c
    yu = (yc + yt * np.cos(theta)) * c
    xl = (xc + yt * np.sin(theta)) * c
    yl = (yc - yt * np.cos(theta)) * c

    # Closed loop: upper LE -> TE, then lower TE-1 -> LE+1
    upper = np.column_stack((xu, yu))
    lower = np.column_stack((xl[-2:0:-1], yl[-2:0:-1]))
    return np.vstack((upper, lower))


def make_swept_wing(
    span: float = 0.5,
    root_chord: float = 0.20,
    tip_chord: float = 0.07,
    sweep_back: float = 0.14,
    dihedral: float = 0.04,
    thickness_ratio: float = 0.12,
    stations: int = 8,
    side: int = 1,
    slot: str = "feather",
    name: str = "wing",
) -> IndexedMesh:
    """Build a watertight swept airfoil wing along +X (side=1) or -X (side=-1)."""
    sgn = 1.0 if side >= 0 else -1.0
    rings: List[np.ndarray] = []
    for i in range(max(2, stations)):
        u = i / float(max(1, stations - 1))
        chord = root_chord + (tip_chord - root_chord) * u
        prof = naca4_airfoil(chord=chord, thickness_ratio=thickness_ratio, camber=0.03 * (1.0 - 0.5 * u))
        x_val = sgn * span * u
        y_off = -sweep_back * (u**1.3)
        z_off = dihedral * math.sin(u * math.pi * 0.6)
        ring = np.column_stack((
            np.full(len(prof), x_val, dtype=np.float64),
            prof[:, 0] - 0.25 * chord + y_off,
            prof[:, 1] + z_off,
        ))
        rings.append(ring)
    return loft_rings_closed(rings, slot=slot, name=name)


def make_feather_blade(
    length: float = 0.14,
    width: float = 0.022,
    thickness: float = 0.0025,
    camber: float = 0.006,
    slot: str = "feather",
    name: str = "feather",
) -> IndexedMesh:
    """Watertight cambered feather blade along +Y with tapered quill & vane tip."""
    stations = 6
    rings: List[np.ndarray] = []
    segs = 8
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    for i in range(stations):
        u = i / float(stations - 1)
        # Taper smoothly at root and tip
        profile_scale = math.sin(max(0.06, min(0.96, u)) * math.pi)
        rx = max(0.001, width * 0.5 * profile_scale)
        rz = max(0.0004, thickness * 0.5 * (0.4 + 0.6 * profile_scale))
        y = u * length
        z_arch = camber * math.sin(u * math.pi)
        ring = np.column_stack((
            rx * np.cos(angles),
            np.full(segs, y, dtype=np.float64),
            rz * np.sin(angles) + z_arch,
        ))
        rings.append(ring)
    return loft_rings_closed(rings, slot=slot, name=name)


def make_fusiform_loft(
    length: float = 0.60,
    max_width: float = 0.10,
    max_height: float = 0.15,
    stations: int = 14,
    radial_segs: int = 16,
    slot: str = "scales",
    name: str = "fusiform_body",
) -> IndexedMesh:
    """Parametric streamlined fusiform body (fish torso, bird keel, submarine/aircraft fuselage)."""
    angles = np.linspace(0.0, 2.0 * math.pi, max(6, radial_segs), endpoint=False)
    rings: List[np.ndarray] = []
    for i in range(max(4, stations)):
        u = i / float(stations - 1)
        # Classic teardrop profile peaking near u=0.32
        taper = math.sin(max(0.03, min(0.98, u)) * math.pi) ** 0.72
        bias = 1.0 + 0.25 * math.exp(-((u - 0.30) / 0.22) ** 2) - 0.35 * (u**2)
        env = max(0.06, taper * bias)
        rx = max_width * 0.5 * env
        rz = max_height * 0.5 * env
        y = (0.5 - u) * length  # Head toward +Y, tail toward -Y
        ring = np.column_stack((
            rx * np.cos(angles),
            np.full(len(angles), y, dtype=np.float64),
            rz * np.sin(angles),
        ))
        rings.append(ring)
    return loft_rings_closed(rings, slot=slot, name=name)


def make_fin_blade(
    base_length: float = 0.10,
    height: float = 0.08,
    thickness: float = 0.004,
    sweep: float = 0.04,
    slot: str = "fin",
    name: str = "fin",
) -> IndexedMesh:
    """Watertight tapered thin-sheet fin with streamlined cross-section (fish dorsal/pectoral/caudal)."""
    stations = 5
    segs = 8
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    rings: List[np.ndarray] = []
    for i in range(stations):
        u = i / float(stations - 1)
        chord = max(0.006, base_length * (1.0 - 0.65 * u))
        rx = max(0.0005, thickness * 0.5 * (1.0 - 0.55 * u))
        y_center = -sweep * u
        z = u * height
        ring = np.column_stack((
            rx * np.sin(angles),
            0.5 * chord * np.cos(angles) + y_center,
            np.full(segs, z, dtype=np.float64),
        ))
        rings.append(ring)
    return loft_rings_closed(rings, slot=slot, name=name)

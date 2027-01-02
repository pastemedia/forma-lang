"""Omega Geometry SDK v0.2: primitives, profiles, revolve, sweep, loft, bevel, UV, LOD, terrain, SVG, native CSG."""

from __future__ import annotations

import ctypes
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .diagnostics import GeometryError, ResourceLimitError


# --- Native C++ ABI Bindings ---

class _OmegaMeshBuffer(ctypes.Structure):
    _fields_ = [
        ("vertices", ctypes.POINTER(ctypes.c_double)),
        ("num_vertices", ctypes.c_uint32),
        ("indices", ctypes.POINTER(ctypes.c_uint32)),
        ("num_triangles", ctypes.c_uint32),
        ("face_slots", ctypes.POINTER(ctypes.c_int32)),
        ("status", ctypes.c_int32),
        ("error_msg", ctypes.c_char * 256),
    ]


class _OmegaTopologyReport(ctypes.Structure):
    _fields_ = [
        ("is_watertight", ctypes.c_int32),
        ("is_manifold", ctypes.c_int32),
        ("is_consistently_oriented", ctypes.c_int32),
        ("boundary_edges", ctypes.c_uint32),
        ("non_manifold_edges", ctypes.c_uint32),
        ("degenerate_triangles", ctypes.c_uint32),
        ("connected_components", ctypes.c_uint32),
        ("signed_volume", ctypes.c_double),
        ("surface_area", ctypes.c_double),
        ("aabb_min", ctypes.c_double * 3),
        ("aabb_max", ctypes.c_double * 3),
    ]


def _load_native_lib() -> Optional[ctypes.CDLL]:
    candidates = [
        Path(__file__).resolve().parent.parent / "native" / "omega_geometry" / "libomega_geometry.so",
        Path(__file__).resolve().parent / "libomega_geometry.so",
        Path(__file__).resolve().parent.parent / "native" / "omega_geometry" / "omega_geometry.dll",
    ]
    for p in candidates:
        if p.is_file():
            lib = ctypes.CDLL(str(p))
            lib.omega_csg_op.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_uint32,
            ]
            lib.omega_csg_op.restype = ctypes.POINTER(_OmegaMeshBuffer)
            lib.omega_mesh_free.argtypes = [ctypes.POINTER(_OmegaMeshBuffer)]
            lib.omega_mesh_free.restype = None
            lib.omega_validate_mesh.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(_OmegaTopologyReport),
            ]
            lib.omega_validate_mesh.restype = ctypes.c_int32
            return lib
    return None


_NATIVE_LIB = _load_native_lib()


@dataclass
class GeometryBudget:
    max_nodes: int = 10_000
    max_triangles: int = 1_000_000
    max_vertices: int = 1_000_000
    cancelled: bool = False


@dataclass
class TopologyReport:
    is_watertight: bool
    is_manifold: bool
    is_consistently_oriented: bool
    boundary_edges: int
    non_manifold_edges: int
    degenerate_triangles: int
    connected_components: int
    signed_volume: float
    surface_area: float
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "is_watertight": self.is_watertight,
            "is_manifold": self.is_manifold,
            "is_consistently_oriented": self.is_consistently_oriented,
            "boundary_edges": self.boundary_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "degenerate_triangles": self.degenerate_triangles,
            "connected_components": self.connected_components,
            "signed_volume_m3": self.signed_volume,
            "surface_area_m2": self.surface_area,
            "aabb_min": list(self.aabb_min),
            "aabb_max": list(self.aabb_max),
        }


@dataclass
class Profile2D:
    points: np.ndarray  # (N, 2) float64, CCW, closed simple polygon


@dataclass
class IndexedMesh:
    vertices: np.ndarray  # (V, 3) float64, Z-up, metres
    indices: np.ndarray  # (T, 3) uint32
    face_slots: np.ndarray  # (T,) int32
    slot_names: List[str] = field(default_factory=lambda: ["default"])
    representation: str = "MeshSolid"  # MeshSolid | Mesh | EmptySolid
    name: str = ""
    stable_id: str = ""
    corner_uvs: Optional[np.ndarray] = None  # (T, 3, 2) float32 face-corner UVs
    lod_error_m: Optional[float] = None

    def copy(self) -> "IndexedMesh":
        return IndexedMesh(
            vertices=self.vertices.copy(),
            indices=self.indices.copy(),
            face_slots=self.face_slots.copy(),
            slot_names=list(self.slot_names),
            representation=self.representation,
            name=self.name,
            stable_id=self.stable_id,
            corner_uvs=self.corner_uvs.copy() if self.corner_uvs is not None else None,
            lod_error_m=self.lod_error_m,
        )

    def with_slot(self, slot_name: str) -> "IndexedMesh":
        m = self.copy()
        m.slot_names = [slot_name]
        m.face_slots = np.zeros(len(m.indices), dtype=np.int32)
        return m


@dataclass
class GeometryGroup:
    children: List["GeometryValue"]
    name: str = ""
    stable_id: str = ""


GeometryValue = IndexedMesh | GeometryGroup | Profile2D


def validate_mesh(mesh: IndexedMesh) -> TopologyReport:
    if mesh.representation == "EmptySolid" or len(mesh.indices) == 0 or len(mesh.vertices) == 0:
        return TopologyReport(
            is_watertight=False,
            is_manifold=False,
            is_consistently_oriented=False,
            boundary_edges=0,
            non_manifold_edges=0,
            degenerate_triangles=0,
            connected_components=0,
            signed_volume=0.0,
            surface_area=0.0,
            aabb_min=(0.0, 0.0, 0.0),
            aabb_max=(0.0, 0.0, 0.0),
        )

    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    idx = np.ascontiguousarray(mesh.indices, dtype=np.uint32)

    if _NATIVE_LIB is not None:
        rep = _OmegaTopologyReport()
        rc = _NATIVE_LIB.omega_validate_mesh(
            verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            verts.shape[0],
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            idx.shape[0],
            ctypes.byref(rep),
        )
        if rc != 0:
            raise GeometryError("E3001", f"Native mesh validation failed with error code {rc}", operation="validate")
        return TopologyReport(
            is_watertight=bool(rep.is_watertight),
            is_manifold=bool(rep.is_manifold),
            is_consistently_oriented=bool(rep.is_consistently_oriented),
            boundary_edges=int(rep.boundary_edges),
            non_manifold_edges=int(rep.non_manifold_edges),
            degenerate_triangles=int(rep.degenerate_triangles),
            connected_components=int(rep.connected_components),
            signed_volume=float(rep.signed_volume),
            surface_area=float(rep.surface_area),
            aabb_min=(float(rep.aabb_min[0]), float(rep.aabb_min[1]), float(rep.aabb_min[2])),
            aabb_max=(float(rep.aabb_max[0]), float(rep.aabb_max[1]), float(rep.aabb_max[2])),
        )

    v0 = verts[idx[:, 0]]
    v1 = verts[idx[:, 1]]
    v2 = verts[idx[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    degen = int(np.sum(areas < 1e-13))
    directed: Dict[Tuple[int, int], int] = {}
    undirected: Dict[Tuple[int, int], int] = {}
    for a, b, c in idx:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected[key] = undirected.get(key, 0) + 1
    boundary = sum(1 for c in undirected.values() if c == 1)
    non_man = sum(1 for c in undirected.values() if c > 2)
    oriented = boundary == 0 and non_man == 0 and all(
        directed.get((u, v), 0) == 1 and directed.get((v, u), 0) == 1 for u, v in undirected
    )
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    return TopologyReport(
        is_watertight=(boundary == 0 and non_man == 0),
        is_manifold=(non_man == 0),
        is_consistently_oriented=oriented,
        boundary_edges=boundary,
        non_manifold_edges=non_man,
        degenerate_triangles=degen,
        connected_components=1,
        signed_volume=vol,
        surface_area=float(areas.sum()),
        aabb_min=(float(mn[0]), float(mn[1]), float(mn[2])),
        aabb_max=(float(mx[0]), float(mx[1]), float(mx[2])),
    )


def ensure_valid_solid(mesh: IndexedMesh, op: str) -> TopologyReport:
    if mesh.representation != "MeshSolid":
        raise GeometryError(
            "E3010",
            f"Operation '{op}' requires a valid closed MeshSolid (got {mesh.representation})",
            operation=op,
        )
    rep = validate_mesh(mesh)
    if not (rep.is_watertight and rep.is_manifold and rep.is_consistently_oriented):
        raise GeometryError(
            "E3011",
            f"Non-manifold or open mesh rejected for solid operation '{op}' "
            f"(boundary_edges={rep.boundary_edges}, non_manifold_edges={rep.non_manifold_edges})",
            operation=op,
            details=rep.to_dict(),
        )
    if rep.signed_volume <= 0.0:
        raise GeometryError(
            "E3012",
            f"Solid has non-positive signed volume ({rep.signed_volume:.6e} m3) in '{op}'",
            operation=op,
        )
    return rep


# --- Primitives (Canonical Z-up, centred at local origin) ---

def make_box(x: float, y: float, z: float, slot: str = "default") -> IndexedMesh:
    if x <= 0 or y <= 0 or z <= 0:
        raise GeometryError("E3020", f"box dimensions must be > 0, got ({x}, {y}, {z})", operation="box")
    hx, hy, hz = x / 2.0, y / 2.0, z / 2.0
    verts = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    indices = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.uint32,
    )
    return IndexedMesh(vertices=verts, indices=indices, face_slots=np.zeros(len(indices), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


def make_cylinder(r: float, h: float, segments: int, slot: str = "default") -> IndexedMesh:
    if r <= 0 or h <= 0 or segments < 3:
        raise GeometryError("E3021", f"Invalid cylinder parameters r={r}, h={h}, segments={segments}", operation="cylinder")
    hz = h / 2.0
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles) * r
    sin_a = np.sin(angles) * r

    verts = np.zeros((2 + 2 * segments, 3), dtype=np.float64)
    verts[0] = [0.0, 0.0, -hz]
    verts[1] = [0.0, 0.0, hz]
    for i in range(segments):
        verts[2 + i] = [cos_a[i], sin_a[i], -hz]
        verts[2 + segments + i] = [cos_a[i], sin_a[i], hz]

    tris: List[Tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = 2 + i, 2 + nxt
        t0, t1 = 2 + segments + i, 2 + segments + nxt
        tris.append((0, b1, b0))
        tris.append((1, t0, t1))
        tris.append((b0, b1, t1))
        tris.append((b0, t1, t0))

    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


def make_sphere(r: float, segments: int, rings: int, slot: str = "default") -> IndexedMesh:
    if r <= 0 or segments < 3 or rings < 2:
        raise GeometryError("E3022", f"Invalid sphere parameters r={r}, segments={segments}, rings={rings}", operation="sphere")

    verts_list: List[List[float]] = [[0.0, 0.0, r]]
    for ring in range(1, rings):
        phi = math.pi * ring / rings
        z = r * math.cos(phi)
        rho = r * math.sin(phi)
        for seg in range(segments):
            theta = 2.0 * math.pi * seg / segments
            verts_list.append([rho * math.cos(theta), rho * math.sin(theta), z])
    south_idx = len(verts_list)
    verts_list.append([0.0, 0.0, -r])

    tris: List[Tuple[int, int, int]] = []
    for seg in range(segments):
        nxt = (seg + 1) % segments
        tris.append((0, 1 + seg, 1 + nxt))
    for ring in range(rings - 2):
        r0 = 1 + ring * segments
        r1 = 1 + (ring + 1) * segments
        for seg in range(segments):
            nxt = (seg + 1) % segments
            a, b = r0 + seg, r0 + nxt
            c, d = r1 + seg, r1 + nxt
            tris.append((a, c, d))
            tris.append((a, d, b))
    last_ring = 1 + (rings - 2) * segments
    for seg in range(segments):
        nxt = (seg + 1) % segments
        tris.append((south_idx, last_ring + nxt, last_ring + seg))

    verts = np.array(verts_list, dtype=np.float64)
    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


# --- 2D Profile Validation & Ear-Clipping Extrusion ---

def _seg_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return ((o1 > 1e-12 and o2 < -1e-12) or (o1 < -1e-12 and o2 > 1e-12)) and (
        (o3 > 1e-12 and o4 < -1e-12) or (o3 < -1e-12 and o4 > 1e-12)
    )


def make_polygon_profile(points: List[List[float]]) -> Profile2D:
    pts = np.array(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise GeometryError("E3030", "Polygon profile requires at least 3 2D points", operation="polygon")
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-12:
        pts = pts[:-1]
    if len(pts) < 3:
        raise GeometryError("E3031", "Polygon profile has fewer than 3 distinct vertices", operation="polygon")

    n = len(pts)
    for i in range(n):
        if np.linalg.norm(pts[(i + 1) % n] - pts[i]) < 1e-12:
            raise GeometryError("E3032", f"Duplicate consecutive vertices in polygon at index {i}", operation="polygon")

    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _seg_intersect(a, b, pts[j], pts[(j + 1) % n]):
                raise GeometryError("E3033", "Self-intersecting 2D polygon profile rejected", operation="polygon")

    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if abs(area2) < 1e-14:
        raise GeometryError("E3034", "Degenerate zero-area 2D polygon profile rejected", operation="polygon")
    if area2 < 0:
        pts = pts[::-1].copy()
    return Profile2D(points=pts)


def _ear_clip_triangulate(pts: np.ndarray) -> List[Tuple[int, int, int]]:
    remaining = list(range(len(pts)))
    tris: List[Tuple[int, int, int]] = []

    def cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return cross2(a, b, p) >= -1e-12 and cross2(b, c, p) >= -1e-12 and cross2(c, a, p) >= -1e-12

    guard = len(remaining) * len(remaining) + 10
    while len(remaining) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(remaining)
        for i in range(m):
            i_prev, i_curr, i_next = remaining[(i - 1) % m], remaining[i], remaining[(i + 1) % m]
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            if cross2(a, b, c) <= 1e-14:
                continue
            if not any(k not in (i_prev, i_curr, i_next) and point_in_tri(pts[k], a, b, c) for k in remaining):
                tris.append((i_prev, i_curr, i_next))
                remaining.pop(i)
                ear_found = True
                break
        if not ear_found:
            raise GeometryError("E3035", "Failed to triangulate polygon profile", operation="extrude")
    if len(remaining) == 3:
        tris.append((remaining[0], remaining[1], remaining[2]))
    return tris


def extrude_profile(profile: Profile2D, h: float, slot: str = "default") -> IndexedMesh:
    if h <= 0:
        raise GeometryError("E3036", f"extrude height must be > 0, got {h}", operation="extrude")
    pts = profile.points
    n = len(pts)
    cap_tris = _ear_clip_triangulate(pts)

    verts = np.zeros((2 * n, 3), dtype=np.float64)
    verts[:n, :2] = pts
    verts[:n, 2] = 0.0
    verts[n:, :2] = pts
    verts[n:, 2] = h

    tris: List[Tuple[int, int, int]] = []
    for a, b, c in cap_tris:
        tris.append((a, c, b))
    for a, b, c in cap_tris:
        tris.append((n + a, n + b, n + c))
    for i in range(n):
        nxt = (i + 1) % n
        tris.append((i, nxt, n + nxt))
        tris.append((i, n + nxt, n + i))

    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


# --- v0.2 Surface & Procedural Generators: Revolve, Sweep, Loft, Bevel, UV, LOD, Terrain, SVG ---

def revolve_profile(profile: Profile2D, angle_rad: float, segments: int, slot: str = "default") -> IndexedMesh:
    """Revolve a closed 2D profile in XZ plane (r=x >= 0, z=y) around the Z axis."""
    if segments < 3:
        raise GeometryError("E3100", f"revolve requires segments >= 3, got {segments}", operation="revolve")
    if angle_rad <= 0.0 or angle_rad > 2.0 * math.pi + 1e-9:
        raise GeometryError("E3101", f"revolve angle must be in (0, 360deg], got {math.degrees(angle_rad):.2f}deg", operation="revolve")

    pts = profile.points
    if np.any(pts[:, 0] < -1e-12):
        raise GeometryError(
            "E3102",
            "revolve profile points must have radial coordinate X >= 0 (profile lies in +X/Z half-plane)",
            operation="revolve",
        )

    is_full = abs(angle_rad - 2.0 * math.pi) < 1e-7
    n = len(pts)
    num_slices = segments if is_full else segments + 1
    angles = np.linspace(0.0, angle_rad, num_slices, endpoint=not is_full)

    # Map each (slice, pt_idx) to a vertex index; points on the axis (x <= 1e-11) share one pole vertex!
    verts_list: List[List[float]] = []
    ring_vid = np.full((num_slices, n), -1, dtype=np.int64)
    axis_vid: Dict[int, int] = {}

    for j in range(n):
        r, z = float(pts[j, 0]), float(pts[j, 1])
        if r <= 1e-11:
            vid = len(verts_list)
            verts_list.append([0.0, 0.0, z])
            axis_vid[j] = vid
            ring_vid[:, j] = vid
        else:
            for s in range(num_slices):
                th = float(angles[s])
                ring_vid[s, j] = len(verts_list)
                verts_list.append([r * math.cos(th), r * math.sin(th), z])

    tris: List[Tuple[int, int, int]] = []
    step_count = segments
    for s in range(step_count):
        s_next = (s + 1) % num_slices
        for j in range(n):
            j_next = (j + 1) % n
            a = int(ring_vid[s, j])
            b = int(ring_vid[s_next, j])
            c = int(ring_vid[s_next, j_next])
            d = int(ring_vid[s, j_next])
            # Skip segments lying completely on the axis (both a==b and d==c)
            if a == b and c == d:
                continue
            if a == b:
                # Bottom pole fan triangle
                if a != c and c != d and d != a:
                    tris.append((a, c, d))
            elif c == d:
                # Top pole fan triangle
                if a != b and b != c and c != a:
                    tris.append((a, b, c))
            else:
                tris.append((a, b, c))
                tris.append((a, c, d))

    # Partial revolution end caps
    if not is_full:
        cap_tris = _ear_clip_triangulate(pts)
        for p0, p1, p2 in cap_tris:
            # Start cap (s=0, outward normal -Y)
            tris.append((int(ring_vid[0, p0]), int(ring_vid[0, p1]), int(ring_vid[0, p2])))
            # End cap (s=num_slices-1, outward normal opposite)
            tris.append((int(ring_vid[num_slices - 1, p0]), int(ring_vid[num_slices - 1, p2]), int(ring_vid[num_slices - 1, p1])))

    verts = np.array(verts_list, dtype=np.float64)
    idx = np.array(tris, dtype=np.uint32)
    mesh = IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")
    # Ensure outward orientation (positive signed volume)
    rep = validate_mesh(mesh)
    if rep.signed_volume < 0.0:
        mesh.indices = mesh.indices[:, [0, 2, 1]].copy()
    return mesh


def sweep_profile(profile: Profile2D, path_points: List[List[float]], slot: str = "default") -> IndexedMesh:
    """Sweep a closed 2D profile along a 3D polyline using parallel-transport (Bishop) frames."""
    path = np.array(path_points, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise GeometryError("E3110", "sweep path requires at least 2 3D points", operation="sweep")

    # Compute tangents at each path station
    m = len(path)
    tangents = np.zeros((m, 3), dtype=np.float64)
    for i in range(m):
        if i == 0:
            t = path[1] - path[0]
        elif i == m - 1:
            t = path[-1] - path[-2]
        else:
            t = path[i + 1] - path[i - 1]
        nl = np.linalg.norm(t)
        if nl < 1e-12:
            raise GeometryError("E3111", f"Duplicate/zero-length sweep path segment at station {i}", operation="sweep")
        tangents[i] = t / nl

    # Initial frame (T0, N0, B0)
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n_vec = np.cross(ref, t0)
    n_vec /= np.linalg.norm(n_vec)
    b_vec = np.cross(t0, n_vec)

    frames = [(n_vec.copy(), b_vec.copy())]
    for i in range(1, m):
        t_prev, t_cur = tangents[i - 1], tangents[i]
        axis = np.cross(t_prev, t_cur)
        sin_a = np.linalg.norm(axis)
        cos_a = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        if sin_a > 1e-10:
            axis = axis / sin_a
            ang = math.atan2(sin_a, cos_a)
            R = _rodrigues_matrix(axis.tolist(), ang)
            n_vec = R @ n_vec
            n_vec = n_vec - np.dot(n_vec, t_cur) * t_cur
            n_vec /= np.linalg.norm(n_vec)
        b_vec = np.cross(t_cur, n_vec)
        frames.append((n_vec.copy(), b_vec.copy()))

    pts = profile.points
    n = len(pts)
    verts = np.zeros((m * n, 3), dtype=np.float64)
    for i in range(m):
        nv, bv = frames[i]
        for j in range(n):
            verts[i * n + j] = path[i] + pts[j, 0] * nv + pts[j, 1] * bv

    tris: List[Tuple[int, int, int]] = []
    for i in range(m - 1):
        r0, r1 = i * n, (i + 1) * n
        for j in range(n):
            jn = (j + 1) % n
            tris.append((r0 + j, r0 + jn, r1 + jn))
            tris.append((r0 + j, r1 + jn, r1 + j))

    cap_tris = _ear_clip_triangulate(pts)
    for a, b, c in cap_tris:
        tris.append((a, c, b))
        tris.append(((m - 1) * n + a, (m - 1) * n + b, (m - 1) * n + c))

    idx = np.array(tris, dtype=np.uint32)
    mesh = IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")
    if validate_mesh(mesh).signed_volume < 0.0:
        mesh.indices = mesh.indices[:, [0, 2, 1]].copy()
    return mesh


def _resample_ring(pts: np.ndarray, target_n: int) -> np.ndarray:
    """Uniformly resample a closed 2D CCW polygon to target_n points by arc length."""
    if len(pts) == target_n:
        return pts.copy()
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    out = np.zeros((target_n, 2), dtype=np.float64)
    for i in range(target_n):
        s = (i / target_n) * total
        seg_idx = int(np.searchsorted(cum, s, side="right")) - 1
        seg_idx = max(0, min(len(seg_lens) - 1, seg_idx))
        t = (s - cum[seg_idx]) / max(1e-15, seg_lens[seg_idx])
        out[i] = closed[seg_idx] + t * diffs[seg_idx]
    return out


def loft_profiles(profiles: List[Profile2D], heights: List[float], slot: str = "default") -> IndexedMesh:
    """Loft between 2+ closed 2D profiles placed at strictly increasing Z heights."""
    if len(profiles) < 2 or len(profiles) != len(heights):
        raise GeometryError("E3120", "loft requires >= 2 profiles and matching heights list", operation="loft")
    for i in range(len(heights) - 1):
        if heights[i + 1] <= heights[i]:
            raise GeometryError("E3121", "loft heights must be strictly increasing", operation="loft")

    target_n = max(len(p.points) for p in profiles)
    rings = [_resample_ring(p.points, target_n) for p in profiles]
    m = len(rings)

    verts = np.zeros((m * target_n, 3), dtype=np.float64)
    for i, ring in enumerate(rings):
        verts[i * target_n : (i + 1) * target_n, :2] = ring
        verts[i * target_n : (i + 1) * target_n, 2] = heights[i]

    tris: List[Tuple[int, int, int]] = []
    for i in range(m - 1):
        r0, r1 = i * target_n, (i + 1) * target_n
        for j in range(target_n):
            jn = (j + 1) % target_n
            tris.append((r0 + j, r0 + jn, r1 + jn))
            tris.append((r0 + j, r1 + jn, r1 + j))

    # Bottom and top caps
    bot_tris = _ear_clip_triangulate(rings[0])
    top_tris = _ear_clip_triangulate(rings[-1])
    for a, b, c in bot_tris:
        tris.append((a, c, b))
    top_off = (m - 1) * target_n
    for a, b, c in top_tris:
        tris.append((top_off + a, top_off + b, top_off + c))

    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


def bevel_solid(mesh: IndexedMesh, width: float, slot: str = "default") -> IndexedMesh:
    """Constrained v0.2 chamfer bevel for axis-aligned boxes (honestly rejects unsupported topology)."""
    ensure_valid_solid(mesh, "bevel")
    if width <= 0.0:
        raise GeometryError("E3130", f"bevel width must be > 0, got {width}", operation="bevel")
    # Detect axis-aligned box topology (8 vertices, 12 triangles)
    if len(mesh.vertices) != 8 or len(mesh.indices) != 12:
        raise GeometryError(
            "E3131",
            f"v0.2 bevel supports axis-aligned box solids (8 verts, 12 tris); got {len(mesh.vertices)} verts, {len(mesh.indices)} tris",
            operation="bevel",
            repair_hint="Use bevel() on box primitives before Booleans, or wait for v0.4 B-rep fillet/chamfer.",
        )
    mn = mesh.vertices.min(axis=0)
    mx = mesh.vertices.max(axis=0)
    ext = mx - mn
    if width >= 0.49 * float(ext.min()):
        raise GeometryError(
            "E3132",
            f"bevel width ({width*1000:.2f}mm) exceeds half of shortest edge ({float(ext.min())*500:.2f}mm)",
            operation="bevel",
        )
    center = 0.5 * (mn + mx)
    hx, hy, hz = ext[0] / 2.0, ext[1] / 2.0, ext[2] / 2.0
    ix, iy, iz = hx - width, hy - width, hz - width

    # Construct 24-vertex chamfered box (3 vertices per corner, 6 inset faces + 12 edge chamfers + 8 corner tris)
    verts_list: List[List[float]] = []
    # For each corner sign (sx, sy, sz) in {-1, +1}^3, add 3 vertices offset along X, Y, Z faces:
    # idx(sx, sy, sz, face_axis): face_axis 0=X-face, 1=Y-face, 2=Z-face
    cid: Dict[Tuple[int, int, int, int], int] = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts_c = [
                    [center[0] + sx * hx, center[1] + sy * iy, center[2] + sz * iz],  # 0: on X face
                    [center[0] + sx * ix, center[1] + sy * hy, center[2] + sz * iz],  # 1: on Y face
                    [center[0] + sx * ix, center[1] + sy * iy, center[2] + sz * hz],  # 2: on Z face
                ]
                for fa in range(3):
                    cid[(sx, sy, sz, fa)] = len(verts_list)
                    verts_list.append(pts_c[fa])

    tris: List[Tuple[int, int, int]] = []

    def add_quad(a: int, b: int, c: int, d: int, outward: np.ndarray) -> None:
        va, vb, vc = np.array(verts_list[a]), np.array(verts_list[b]), np.array(verts_list[c])
        n = np.cross(vb - va, vc - va)
        if np.dot(n, outward) < 0:
            tris.append((a, c, b))
            tris.append((a, d, c))
        else:
            tris.append((a, b, c))
            tris.append((a, c, d))

    # 6 inset main faces
    for sx in (-1, 1):
        add_quad(cid[(sx, -1, -1, 0)], cid[(sx, 1, -1, 0)], cid[(sx, 1, 1, 0)], cid[(sx, -1, 1, 0)], np.array([sx, 0, 0]))
    for sy in (-1, 1):
        add_quad(cid[(-1, sy, -1, 1)], cid[(1, sy, -1, 1)], cid[(1, sy, 1, 1)], cid[(-1, sy, 1, 1)], np.array([0, sy, 0]))
    for sz in (-1, 1):
        add_quad(cid[(-1, -1, sz, 2)], cid[(1, -1, sz, 2)], cid[(1, 1, sz, 2)], cid[(-1, 1, sz, 2)], np.array([0, 0, sz]))

    # 12 edge chamfer quads
    for sy in (-1, 1):
        for sz in (-1, 1):
            add_quad(cid[(-1, sy, sz, 1)], cid[(1, sy, sz, 1)], cid[(1, sy, sz, 2)], cid[(-1, sy, sz, 2)], np.array([0, sy, sz]))
    for sx in (-1, 1):
        for sz in (-1, 1):
            add_quad(cid[(sx, -1, sz, 0)], cid[(sx, 1, sz, 0)], cid[(sx, 1, sz, 2)], cid[(sx, -1, sz, 2)], np.array([sx, 0, sz]))
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_quad(cid[(sx, sy, -1, 0)], cid[(sx, sy, 1, 0)], cid[(sx, sy, 1, 1)], cid[(sx, sy, -1, 1)], np.array([sx, sy, 0]))

    # 8 corner triangles
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                a, b, c = cid[(sx, sy, sz, 0)], cid[(sx, sy, sz, 1)], cid[(sx, sy, sz, 2)]
                va, vb, vc = np.array(verts_list[a]), np.array(verts_list[b]), np.array(verts_list[c])
                n = np.cross(vb - va, vc - va)
                if np.dot(n, np.array([sx, sy, sz])) < 0:
                    tris.append((a, c, b))
                else:
                    tris.append((a, b, c))

    verts = np.array(verts_list, dtype=np.float64)
    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(
        vertices=verts,
        indices=idx,
        face_slots=np.zeros(len(idx), dtype=np.int32),
        slot_names=list(mesh.slot_names) if mesh.slot_names else [slot],
        representation="MeshSolid",
    )


def uv_unwrap_mesh(mesh: IndexedMesh, scale_m: float = 1.0) -> IndexedMesh:
    """Box/triplanar UV projection generating face-corner TEXCOORD_0 UVs with seam preservation."""
    m = mesh.copy()
    tris = m.indices
    n_tris = len(tris)
    uvs = np.zeros((n_tris, 3, 2), dtype=np.float32)
    inv_s = 1.0 / max(1e-9, scale_m)

    for i in range(n_tris):
        v0, v1, v2 = m.vertices[tris[i, 0]], m.vertices[tris[i, 1]], m.vertices[tris[i, 2]]
        n = np.abs(np.cross(v1 - v0, v2 - v0))
        dom = int(np.argmax(n))
        for k, v in enumerate((v0, v1, v2)):
            if dom == 0:      # X-dominant -> project YZ
                uvs[i, k] = [v[1] * inv_s, v[2] * inv_s]
            elif dom == 1:    # Y-dominant -> project XZ
                uvs[i, k] = [v[0] * inv_s, v[2] * inv_s]
            else:             # Z-dominant -> project XY
                uvs[i, k] = [v[0] * inv_s, v[1] * inv_s]
    m.corner_uvs = uvs
    return m


def simplify_mesh(mesh: IndexedMesh, target_ratio: float) -> IndexedMesh:
    """Deterministic spatial vertex-clustering LOD reducer with reported geometric error bound."""
    if not (0.05 <= target_ratio <= 1.0):
        raise GeometryError("E3140", f"simplify target_ratio must be in [0.05, 1.0], got {target_ratio}", operation="simplify")
    if len(mesh.indices) <= 12 or target_ratio >= 0.99:
        out = mesh.copy()
        out.representation = "Mesh"
        out.lod_error_m = 0.0
        return out

    mn = mesh.vertices.min(axis=0)
    mx = mesh.vertices.max(axis=0)
    diag = float(np.linalg.norm(mx - mn))
    # Choose grid resolution proportional to sqrt(target_ratio * num_verts)
    grid_n = max(4, int(round(math.pow(len(mesh.vertices) * target_ratio, 1.0 / 3.0) * 1.4)))
    cell = max(1e-9, diag / grid_n)

    quant = np.floor((mesh.vertices - mn) / cell).astype(np.int64)
    cell_map: Dict[Tuple[int, int, int], List[int]] = {}
    for vid, q in enumerate(quant):
        key = (int(q[0]), int(q[1]), int(q[2]))
        cell_map.setdefault(key, []).append(vid)

    new_verts_list: List[np.ndarray] = []
    old_to_new = np.zeros(len(mesh.vertices), dtype=np.uint32)
    max_err = 0.0
    for key in sorted(cell_map.keys()):
        vids = cell_map[key]
        pts = mesh.vertices[vids]
        centroid = pts.mean(axis=0)
        err = float(np.linalg.norm(pts - centroid, axis=1).max())
        if err > max_err:
            max_err = err
        nid = len(new_verts_list)
        new_verts_list.append(centroid)
        for v in vids:
            old_to_new[v] = nid

    new_tris = []
    new_slots = []
    for i, t in enumerate(mesh.indices):
        a, b, c = int(old_to_new[t[0]]), int(old_to_new[t[1]]), int(old_to_new[t[2]])
        if a != b and b != c and c != a:
            new_tris.append((a, b, c))
            new_slots.append(int(mesh.face_slots[i]))

    if not new_tris:
        out = mesh.copy()
        out.representation = "Mesh"
        out.lod_error_m = 0.0
        return out

    return IndexedMesh(
        vertices=np.array(new_verts_list, dtype=np.float64),
        indices=np.array(new_tris, dtype=np.uint32),
        face_slots=np.array(new_slots, dtype=np.int32),
        slot_names=list(mesh.slot_names),
        representation="Mesh",  # LOD is a preview/delivery Mesh, never replaces exact solid
        lod_error_m=max_err,
    )


def make_heightfield(
    width: float, depth: float, max_height: float, rows: int, cols: int, seed: int, slot: str = "terrain"
) -> IndexedMesh:
    """Deterministic seeded multi-octave terrain tile with watertight solid base at Z=0."""
    if width <= 0 or depth <= 0 or max_height <= 0 or rows < 2 or cols < 2:
        raise GeometryError("E3150", "Invalid heightfield parameters", operation="heightfield")
    if rows * cols > 250_000:
        raise ResourceLimitError("E6005", "heightfield grid exceeds 250k vertex cap", operation="heightfield")

    # Deterministic smooth value-noise octaves via seeded trig harmonics (cross-platform reproducible!)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    xs = np.linspace(-width / 2.0, width / 2.0, cols)
    ys = np.linspace(-depth / 2.0, depth / 2.0, rows)
    X, Y = np.meshgrid(xs, ys)
    u = (X + width / 2.0) / width
    v = (Y + depth / 2.0) / depth

    Z = np.zeros_like(X, dtype=np.float64)
    amp = 0.55
    for octave in range(4):
        freq = 2.0 ** octave
        px = float(rng.uniform(0.0, 2.0 * math.pi))
        py = float(rng.uniform(0.0, 2.0 * math.pi))
        ang = float(rng.uniform(0.0, math.pi))
        rx = u * math.cos(ang) - v * math.sin(ang)
        ry = u * math.sin(ang) + v * math.cos(ang)
        Z += amp * (0.5 + 0.5 * np.sin(2.0 * math.pi * freq * rx + px) * np.cos(2.0 * math.pi * freq * ry + py))
        amp *= 0.5
    Z = (Z - Z.min()) / max(1e-12, float(Z.max() - Z.min())) * max_height
    base_thick = max_height * 0.15
    Z = Z + base_thick  # ensure strictly positive height above Z=0 base

    # Top surface vertices: 0 .. rows*cols - 1
    top_verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    # Bottom surface vertices: rows*cols .. 2*rows*cols - 1
    bot_verts = np.stack([X.ravel(), Y.ravel(), np.zeros(rows * cols, dtype=np.float64)], axis=1)
    verts = np.vstack([top_verts, bot_verts])
    off = rows * cols

    tris: List[Tuple[int, int, int]] = []
    # Top and bottom surfaces
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00 = r * cols + c
            i10 = i00 + 1
            i01 = (r + 1) * cols + c
            i11 = i01 + 1
            # Top (+Z)
            tris.append((i00, i10, i11))
            tris.append((i00, i11, i01))
            # Bottom (-Z)
            tris.append((off + i00, off + i11, off + i10))
            tris.append((off + i00, off + i01, off + i11))

    # 4 watertight side skirts
    for c in range(cols - 1):
        # South edge (r=0, outward -Y)
        a, b = c, c + 1
        tris.append((off + a, off + b, b))
        tris.append((off + a, b, a))
        # North edge (r=rows-1, outward +Y)
        a, b = (rows - 1) * cols + c, (rows - 1) * cols + c + 1
        tris.append((a, b, off + b))
        tris.append((a, off + b, off + a))
    for r in range(rows - 1):
        # West edge (c=0, outward -X)
        a, b = r * cols, (r + 1) * cols
        tris.append((a, b, off + b))
        tris.append((a, off + b, off + a))
        # East edge (c=cols-1, outward +X)
        a, b = r * cols + (cols - 1), (r + 1) * cols + (cols - 1)
        tris.append((off + a, off + b, b))
        tris.append((off + a, b, a))

    idx = np.array(tris, dtype=np.uint32)
    return IndexedMesh(vertices=verts, indices=idx, face_slots=np.zeros(len(idx), dtype=np.int32), slot_names=[slot], representation="MeshSolid")


def import_svg_profile(svg_path: Path, scale_m_per_unit: float = 1e-3) -> Profile2D:
    """Import a closed 2D contour from a GSL/SVG file, transforming page Y-down to modelling Y-up metres."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    pts: List[List[float]] = []

    def strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    for elem in root.iter():
        tag = strip_ns(elem.tag)
        if tag == "polygon":
            raw = elem.attrib.get("points", "").strip()
            nums = [float(x) for x in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", raw)]
            for i in range(0, len(nums) - 1, 2):
                pts.append([nums[i] * scale_m_per_unit, -nums[i + 1] * scale_m_per_unit])
            if pts:
                break
        elif tag == "rect":
            x = float(elem.attrib.get("x", 0.0))
            y = float(elem.attrib.get("y", 0.0))
            w = float(elem.attrib.get("width", 0.0))
            h = float(elem.attrib.get("height", 0.0))
            s = scale_m_per_unit
            pts = [[x * s, -y * s], [(x + w) * s, -y * s], [(x + w) * s, -(y + h) * s], [x * s, -(y + h) * s]]
            break
        elif tag == "path":
            d = elem.attrib.get("d", "")
            tokens = re.findall(r"[MmLlHhVvZz]|[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", d)
            cx, cy = 0.0, 0.0
            i = 0
            cmd = ""
            while i < len(tokens):
                tk = tokens[i]
                if tk.isalpha():
                    cmd = tk
                    i += 1
                    if cmd in ("Z", "z"):
                        break
                    continue
                if cmd in ("M", "L"):
                    cx, cy = float(tokens[i]), float(tokens[i + 1])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 2
                    if cmd == "M":
                        cmd = "L"
                elif cmd in ("m", "l"):
                    cx += float(tokens[i])
                    cy += float(tokens[i + 1])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 2
                    if cmd == "m":
                        cmd = "l"
                elif cmd == "H":
                    cx = float(tokens[i])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 1
                elif cmd == "h":
                    cx += float(tokens[i])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 1
                elif cmd == "V":
                    cy = float(tokens[i])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 1
                elif cmd == "v":
                    cy += float(tokens[i])
                    pts.append([cx * scale_m_per_unit, -cy * scale_m_per_unit])
                    i += 1
                else:
                    raise GeometryError("E3160", f"Unsupported SVG path command '{cmd}' in {svg_path.name}", operation="svg_profile")
            if pts:
                break

    if len(pts) < 3:
        raise GeometryError("E3161", f"No supported closed 2D polygon/rect/path contour found in {svg_path.name}", operation="svg_profile")
    return make_polygon_profile(pts)


# --- Transforms & Mirror ---

def _rodrigues_matrix(axis: List[float], angle_rad: float) -> np.ndarray:
    ax = np.array(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    kx, ky, kz = ax
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def transform_geometry(geom: GeometryValue, op: str, params: Dict[str, object]) -> GeometryValue:
    if isinstance(geom, GeometryGroup):
        return GeometryGroup(
            children=[transform_geometry(c, op, params) for c in geom.children],
            name=geom.name,
            stable_id=geom.stable_id,
        )
    if isinstance(geom, IndexedMesh):
        m = geom.copy()
        if op == "move":
            delta = np.array(params["delta"], dtype=np.float64)
            m.vertices = m.vertices + delta
        elif op == "rotate":
            R = _rodrigues_matrix(params["axis"], float(params["angle_rad"]))  # type: ignore[arg-type]
            m.vertices = m.vertices @ R.T
        elif op == "scale":
            factors = np.array(params["factors"], dtype=np.float64)
            m.vertices = m.vertices * factors
            if float(factors[0] * factors[1] * factors[2]) < 0.0:
                m.indices = m.indices[:, [0, 2, 1]].copy()
        elif op == "mirror":
            n = np.array(params["normal"], dtype=np.float64)
            n = n / np.linalg.norm(n)
            H = np.eye(3) - 2.0 * np.outer(n, n)  # det(H) = -1
            m.vertices = m.vertices @ H.T
            m.indices = m.indices[:, [0, 2, 1]].copy()  # flip winding to preserve outward normals
        else:
            raise GeometryError("E3040", f"Unknown transform '{op}'", operation=op)
        return m
    raise GeometryError("E3041", f"Cannot apply transform '{op}' to {type(geom).__name__}", operation=op)


# --- Native CSG Boolean Operations ---

def detect_csg_backend() -> Dict[str, Any]:
    """Return active CSG backend metadata ('manifold3d' when installed, else 'omega_bsp_cpp')."""
    forced = os.environ.get("FORMA_CSG_BACKEND", "auto").strip().lower()
    m3d = None
    if forced != "omega_bsp":
        try:
            import manifold3d as m3d  # type: ignore
        except ImportError:
            m3d = None
    if m3d is not None and forced in ("auto", "manifold", "manifold3d"):
        ver = ".".join(str(x) for x in m3d.version()) if hasattr(m3d, "version") else "unknown"
        return {"backend": "manifold3d", "version": ver, "precision": "f64", "fallback_available": _NATIVE_LIB is not None}
    return {"backend": "omega_bsp_cpp", "version": "1.3.0", "precision": "f64", "fallback_available": False}


def _csg_boolean_manifold(
    a: IndexedMesh,
    b: IndexedMesh,
    op: str,
    slots_a: np.ndarray,
    slots_b: np.ndarray,
    slot_names: List[str],
    budget: GeometryBudget,
) -> Optional[IndexedMesh]:
    """Execute exact manifold CSG via elalish/manifold (Mesh64) preserving face_id material slots.
    Returns None if manifold3d is unavailable or rejects an input mesh so caller can fall back cleanly.
    """
    forced = os.environ.get("FORMA_CSG_BACKEND", "auto").strip().lower()
    if forced == "omega_bsp":
        return None
    try:
        import manifold3d as m3d  # type: ignore
    except ImportError:
        return None

    va = np.ascontiguousarray(a.vertices, dtype=np.float64)
    ia = np.ascontiguousarray(a.indices, dtype=np.uint32)
    vb = np.ascontiguousarray(b.vertices, dtype=np.float64)
    ib = np.ascontiguousarray(b.indices, dtype=np.uint32)

    if not np.all(np.isfinite(va)) or not np.all(np.isfinite(vb)):
        raise GeometryError("E3052", f"CSG '{op}' failed: Non-finite vertex coordinates", operation=op)

    ma_mesh = m3d.Mesh64(
        vert_properties=va,
        tri_verts=ia,
        face_id=np.ascontiguousarray(slots_a, dtype=np.uint32),
    )
    mb_mesh = m3d.Mesh64(
        vert_properties=vb,
        tri_verts=ib,
        face_id=np.ascontiguousarray(slots_b, dtype=np.uint32),
    )
    ma = m3d.Manifold(ma_mesh)
    mb = m3d.Manifold(mb_mesh)
    if ma.status() != m3d.Error.NoError or mb.status() != m3d.Error.NoError:
        return None

    if op == "union":
        res = ma + mb
    elif op == "difference":
        res = ma - mb
    elif op == "intersect":
        res = ma ^ mb
    else:
        raise GeometryError("E3050", f"Unsupported CSG op '{op}'", operation=op)

    if res.status() != m3d.Error.NoError:
        return None
    if res.is_empty():
        return IndexedMesh(
            vertices=np.zeros((0, 3), dtype=np.float64),
            indices=np.zeros((0, 3), dtype=np.uint32),
            face_slots=np.zeros((0,), dtype=np.int32),
            slot_names=slot_names,
            representation="EmptySolid",
        )
    if res.num_tri() > budget.max_triangles:
        raise ResourceLimitError(
            "E6003",
            f"CSG exceeded max_triangles budget ({budget.max_triangles})",
            operation=op,
        )

    out_mesh = res.to_mesh64()
    verts = np.asarray(out_mesh.vert_properties, dtype=np.float64)[:, :3].copy()
    indices = np.asarray(out_mesh.tri_verts, dtype=np.uint32).copy()
    if out_mesh.face_id is not None and len(out_mesh.face_id) == len(indices):
        fslots = np.clip(np.asarray(out_mesh.face_id, dtype=np.int32), 0, max(0, len(slot_names) - 1)).copy()
    else:
        fslots = np.zeros((len(indices),), dtype=np.int32)

    return IndexedMesh(
        vertices=verts,
        indices=indices,
        face_slots=fslots,
        slot_names=slot_names,
        representation="MeshSolid",
    )


def csg_boolean(a: IndexedMesh, b: IndexedMesh, op: str, budget: GeometryBudget) -> IndexedMesh:
    if budget.cancelled:
        raise ResourceLimitError("E6002", "Evaluation cancelled", operation=op)
    ensure_valid_solid(a, op)
    ensure_valid_solid(b, op)

    op_map = {"union": 0, "difference": 1, "intersect": 2}
    if op not in op_map:
        raise GeometryError("E3050", f"Unsupported CSG op '{op}'", operation=op)

    slot_names = list(a.slot_names)
    b_slot_remap = []
    for sn in b.slot_names:
        if sn in slot_names:
            b_slot_remap.append(slot_names.index(sn))
        else:
            b_slot_remap.append(len(slot_names))
            slot_names.append(sn)
    slots_a = np.ascontiguousarray(a.face_slots, dtype=np.int32)
    slots_b = np.ascontiguousarray(np.array([b_slot_remap[int(s)] for s in b.face_slots], dtype=np.int32))

    # Prefer official elalish/manifold (Mesh64) backend when installed
    manifold_out = _csg_boolean_manifold(a, b, op, slots_a, slots_b, slot_names, budget)
    if manifold_out is not None:
        return manifold_out

    if _NATIVE_LIB is None:
        raise GeometryError("E3051", "Neither manifold3d nor native C++ CSG library (libomega_geometry.so) is available", operation=op)

    va = np.ascontiguousarray(a.vertices, dtype=np.float64)
    ia = np.ascontiguousarray(a.indices, dtype=np.uint32)
    vb = np.ascontiguousarray(b.vertices, dtype=np.float64)
    ib = np.ascontiguousarray(b.indices, dtype=np.uint32)

    buf_ptr = _NATIVE_LIB.omega_csg_op(
        va.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        va.shape[0],
        ia.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ia.shape[0],
        slots_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vb.shape[0],
        ib.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ib.shape[0],
        slots_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        op_map[op],
        budget.max_triangles,
    )
    try:
        buf = buf_ptr.contents
        if buf.status == 1:
            return IndexedMesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                indices=np.zeros((0, 3), dtype=np.uint32),
                face_slots=np.zeros((0,), dtype=np.int32),
                slot_names=slot_names,
                representation="EmptySolid",
            )
        if buf.status < 0:
            msg = buf.error_msg.decode("utf-8", errors="replace")
            if buf.status == -3:
                raise ResourceLimitError("E6003", msg, operation=op)
            raise GeometryError("E3052", f"CSG '{op}' failed: {msg}", operation=op)

        nv = int(buf.num_vertices)
        nt = int(buf.num_triangles)
        verts = np.ctypeslib.as_array(buf.vertices, shape=(nv, 3)).copy()
        indices = np.ctypeslib.as_array(buf.indices, shape=(nt, 3)).copy()
        fslots = np.ctypeslib.as_array(buf.face_slots, shape=(nt,)).copy()
        return IndexedMesh(
            vertices=verts,
            indices=indices,
            face_slots=fslots,
            slot_names=slot_names,
            representation="MeshSolid",
        )
    finally:
        _NATIVE_LIB.omega_mesh_free(buf_ptr)


# --- Geometry Inspection Helpers ---

def collect_meshes(geom: GeometryValue) -> List[IndexedMesh]:
    if isinstance(geom, IndexedMesh):
        return [geom]
    if isinstance(geom, GeometryGroup):
        out: List[IndexedMesh] = []
        for c in geom.children:
            out.extend(collect_meshes(c))
        return out
    return []


def compute_bounds(geom: GeometryValue) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    meshes = [m for m in collect_meshes(geom) if len(m.vertices) > 0]
    if not meshes:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    mn = np.min([m.vertices.min(axis=0) for m in meshes], axis=0)
    mx = np.max([m.vertices.max(axis=0) for m in meshes], axis=0)
    return (float(mn[0]), float(mn[1]), float(mn[2])), (float(mx[0]), float(mx[1]), float(mx[2]))


def compute_volume(geom: GeometryValue) -> float:
    if isinstance(geom, IndexedMesh):
        if geom.representation == "EmptySolid":
            return 0.0
        return validate_mesh(geom).signed_volume
    if isinstance(geom, GeometryGroup):
        return sum(compute_volume(c) for c in geom.children)
    return 0.0


def subdivide_mesh(mesh: IndexedMesh, levels: int, budget: Optional[GeometryBudget] = None) -> IndexedMesh:
    """Loop-style midpoint triangle subdivision (1 <= levels <= 3) with preflight 4^L budget check."""
    ensure_valid_solid(mesh, "subdivide")
    if not (1 <= levels <= 3):
        raise GeometryError("E3170", f"subdivide levels must be in [1, 3], got {levels}", operation="subdivide")
    est_tris = len(mesh.indices) * (4 ** levels)
    if budget and est_tris > budget.max_triangles:
        raise ResourceLimitError(
            "E6008",
            f"subdivide preflight estimated {est_tris} triangles, exceeding budget ({budget.max_triangles})",
            operation="subdivide",
        )

    verts = mesh.vertices.copy()
    tris = mesh.indices.copy()
    slots = mesh.face_slots.copy()

    for _ in range(levels):
        edge_mid: Dict[Tuple[int, int], int] = {}
        new_verts = verts.tolist()
        new_tris = []
        new_slots = []

        def get_mid(u: int, v: int) -> int:
            key = (u, v) if u < v else (v, u)
            if key in edge_mid:
                return edge_mid[key]
            mid = ((verts[u] + verts[v]) * 0.5).tolist()
            idx = len(new_verts)
            new_verts.append(mid)
            edge_mid[key] = idx
            return idx

        for ti, (a, b, c) in enumerate(tris):
            a, b, c = int(a), int(b), int(c)
            ab, bc, ca = get_mid(a, b), get_mid(b, c), get_mid(c, a)
            sl = int(slots[ti])
            new_tris.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
            new_slots.extend([sl, sl, sl, sl])

        verts = np.array(new_verts, dtype=np.float64)
        tris = np.array(new_tris, dtype=np.uint32)
        slots = np.array(new_slots, dtype=np.int32)

    return IndexedMesh(
        vertices=verts,
        indices=tris,
        face_slots=slots,
        slot_names=list(mesh.slot_names),
        representation="MeshSolid",
    )


def twist_solid(mesh: IndexedMesh, total_angle_rad: float) -> IndexedMesh:
    """Twist a MeshSolid smoothly around its local Z axis from z_min (0) to z_max (total_angle_rad)."""
    ensure_valid_solid(mesh, "twist")
    m = mesh.copy()
    z_min = float(m.vertices[:, 2].min())
    z_max = float(m.vertices[:, 2].max())
    span = max(1e-12, z_max - z_min)
    t = (m.vertices[:, 2] - z_min) / span
    ang = t * total_angle_rad
    c = np.cos(ang)
    s = np.sin(ang)
    x = m.vertices[:, 0].copy()
    y = m.vertices[:, 1].copy()
    m.vertices[:, 0] = c * x - s * y
    m.vertices[:, 1] = s * x + c * y
    return m


def taper_solid(mesh: IndexedMesh, top_scale: float) -> IndexedMesh:
    """Taper X/Y cross-section linearly from 1.0 at z_min to top_scale (> 0) at z_max."""
    ensure_valid_solid(mesh, "taper")
    if top_scale <= 0.0:
        raise GeometryError("E3171", f"taper top_scale must be > 0, got {top_scale}", operation="taper")
    m = mesh.copy()
    z_min = float(m.vertices[:, 2].min())
    z_max = float(m.vertices[:, 2].max())
    span = max(1e-12, z_max - z_min)
    t = (m.vertices[:, 2] - z_min) / span
    s = 1.0 + (top_scale - 1.0) * t
    cx = 0.5 * (float(m.vertices[:, 0].min()) + float(m.vertices[:, 0].max()))
    cy = 0.5 * (float(m.vertices[:, 1].min()) + float(m.vertices[:, 1].max()))
    m.vertices[:, 0] = cx + (m.vertices[:, 0] - cx) * s
    m.vertices[:, 1] = cy + (m.vertices[:, 1] - cy) * s
    return m


def make_rounded_rect_profile(w: float, d: float, radius: float, segments: int = 8) -> Profile2D:
    """Create a centred CCW rounded-rectangle Profile2D in XY."""
    if w <= 0 or d <= 0:
        raise GeometryError("E3180", "rounded_rect() requires positive width and depth", operation="rounded_rect")
    if radius < 0 or radius > min(w, d) * 0.5 - 1e-9:
        raise GeometryError(
            "E3181",
            f"rounded_rect() radius {radius:.6g}m must be in [0, min(w, d)/2)",
            operation="rounded_rect",
        )
    if segments < 2 or segments > 64:
        raise GeometryError("E3182", "rounded_rect() segments must be in [2, 64]", operation="rounded_rect")
    if radius <= 1e-12:
        hw, hd = w * 0.5, d * 0.5
        return make_polygon_profile([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])

    hw, hd = w * 0.5 - radius, d * 0.5 - radius
    corners = [
        (hw, -hd, -0.5 * math.pi, 0.0),
        (hw, hd, 0.0, 0.5 * math.pi),
        (-hw, hd, 0.5 * math.pi, math.pi),
        (-hw, -hd, math.pi, 1.5 * math.pi),
    ]
    pts: List[List[float]] = []
    for cx, cy, a0, a1 in corners:
        for i in range(segments + 1):
            ang = a0 + (a1 - a0) * (i / segments)
            px = cx + radius * math.cos(ang)
            py = cy + radius * math.sin(ang)
            if not pts or math.hypot(px - pts[-1][0], py - pts[-1][1]) > 1e-11:
                pts.append([px, py])
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-11:
        pts.pop()
    return make_polygon_profile(pts)


def make_bezier_profile(control_points: List[List[float]], segments_per_span: int = 12) -> Profile2D:
    """Create a smooth closed cubic Bezier (Catmull-Rom) Profile2D through control points."""
    if len(control_points) < 3:
        raise GeometryError("E3183", "bezier_profile() requires at least 3 control points", operation="bezier_profile")
    if segments_per_span < 2 or segments_per_span > 64:
        raise GeometryError("E3184", "bezier_profile() segments must be in [2, 64]", operation="bezier_profile")

    cp = np.asarray(control_points, dtype=np.float64)
    n = len(cp)
    pts: List[List[float]] = []
    for i in range(n):
        p_prev = cp[(i - 1) % n]
        p0 = cp[i]
        p1 = cp[(i + 1) % n]
        p_next = cp[(i + 2) % n]
        b0 = p0
        b1 = p0 + (p1 - p_prev) / 6.0
        b2 = p1 - (p_next - p0) / 6.0
        b3 = p1
        for s in range(segments_per_span):
            t = s / segments_per_span
            u = 1.0 - t
            pt = (u**3) * b0 + 3.0 * (u**2) * t * b1 + 3.0 * u * (t**2) * b2 + (t**3) * b3
            if not pts or math.hypot(float(pt[0]) - pts[-1][0], float(pt[1]) - pts[-1][1]) > 1e-11:
                pts.append([float(pt[0]), float(pt[1])])
    return make_polygon_profile(pts)


def fillet_profile(profile: Profile2D, radius: float, segments: int = 6) -> Profile2D:
    """Round corners of a simple closed Profile2D with circular arcs of given radius."""
    if radius <= 0:
        raise GeometryError("E3185", "fillet_profile() requires positive radius", operation="fillet_profile")
    if segments < 2 or segments > 32:
        raise GeometryError("E3186", "fillet_profile() segments must be in [2, 32]", operation="fillet_profile")

    pts = profile.points
    n = len(pts)
    out: List[List[float]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v_in = p_prev - p_curr
        v_out = p_next - p_curr
        len_in = float(np.linalg.norm(v_in))
        len_out = float(np.linalg.norm(v_out))
        if len_in <= 1e-12 or len_out <= 1e-12:
            continue
        u_in = v_in / len_in
        u_out = v_out / len_out
        dot = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
        theta = math.acos(dot)
        if theta < 1e-4 or abs(math.pi - theta) < 1e-4:
            out.append([float(p_curr[0]), float(p_curr[1])])
            continue
        tan_half = math.tan(theta * 0.5)
        dist = radius / tan_half
        max_dist = min(len_in, len_out) * 0.49
        if dist > max_dist:
            raise GeometryError(
                "E3187",
                f"fillet_profile() radius {radius:.6g}m too large for corner {i} (max tangent dist {max_dist:.6g}m)",
                operation="fillet_profile",
            )
        t_in = p_curr + u_in * dist
        t_out = p_curr + u_out * dist
        bis = u_in + u_out
        bis_len = float(np.linalg.norm(bis))
        if bis_len <= 1e-12:
            out.append([float(p_curr[0]), float(p_curr[1])])
            continue
        bis /= bis_len
        center = p_curr + bis * (radius / math.sin(theta * 0.5))
        a0 = math.atan2(float(t_in[1] - center[1]), float(t_in[0] - center[0]))
        a1 = math.atan2(float(t_out[1] - center[1]), float(t_out[0] - center[0]))
        # Choose shortest angular sweep
        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
        for s in range(segments + 1):
            ang = a0 + da * (s / segments)
            px = float(center[0]) + radius * math.cos(ang)
            py = float(center[1]) + radius * math.sin(ang)
            if not out or math.hypot(px - out[-1][0], py - out[-1][1]) > 1e-11:
                out.append([px, py])
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-11:
        out.pop()
    return make_polygon_profile(out)


def shell_solid(mesh: IndexedMesh, thickness: float) -> IndexedMesh:
    """Create a hollow thin-wall MeshSolid by offsetting an inward closed cavity shell."""
    if thickness <= 0 or not math.isfinite(thickness):
        raise GeometryError("E3188", "shell() requires positive finite thickness", operation="shell")
    outer_rep = ensure_valid_solid(mesh, "shell")
    verts = mesh.vertices.astype(np.float64, copy=True)
    faces = mesh.indices.astype(np.int64, copy=True)
    n_v = len(verts)

    # Compute exact inward plane-intersection offset per vertex using deduplicated incident face normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    if np.any(fn_len <= 1e-15):
        raise GeometryError("E3189", "shell() encountered degenerate face normal", operation="shell")
    unit_fn = fn / fn_len

    inc: List[List[np.ndarray]] = [[] for _ in range(n_v)]
    for f_idx in range(len(faces)):
        n_vec = unit_fn[f_idx]
        for col in range(3):
            vi = int(faces[f_idx, col])
            if not any(float(np.dot(n_vec, prev)) > 1.0 - 1e-7 for prev in inc[vi]):
                inc[vi].append(n_vec)

    inner_verts = verts.copy()
    for vi in range(n_v):
        n_list = inc[vi]
        if not n_list:
            continue
        A = np.vstack(n_list)
        b = np.full(len(n_list), -thickness, dtype=np.float64)
        # Minimum-norm least-squares solution to n_k . delta = -thickness
        delta, _, _, _ = np.linalg.lstsq(A, b, rcond=1e-6)
        inner_verts[vi] = verts[vi] + delta

    inner_mesh = IndexedMesh(
        vertices=inner_verts,
        indices=faces.copy(),
        face_slots=mesh.face_slots.copy(),
        slot_names=list(mesh.slot_names),
        representation="MeshSolid",
    )
    inner_rep = validate_mesh(inner_mesh)
    if not inner_rep.is_watertight or inner_rep.signed_volume <= 0 or inner_rep.signed_volume >= outer_rep.signed_volume:
        raise GeometryError(
            "E3190",
            f"shell() thickness {thickness:.6g}m collapses or inverts solid",
            operation="shell",
        )

    # Combine outer shell (CCW) + flipped inner cavity shell (CW)
    combined_verts = np.vstack([verts, inner_verts])
    flipped_inner_faces = faces[:, [0, 2, 1]] + n_v
    combined_faces = np.vstack([faces, flipped_inner_faces])
    out = IndexedMesh(
        vertices=combined_verts,
        indices=combined_faces,
        face_slots=np.concatenate([mesh.face_slots, mesh.face_slots]),
        slot_names=list(mesh.slot_names),
        name=mesh.name,
        stable_id=mesh.stable_id,
        representation="MeshSolid",
    )
    ensure_valid_solid(out, "shell")
    return out

"""FormaLang Best-in-Class Parametric Domain Asset Builders.

Demonstrates FormaLang's hybrid multi-representation engine across all 6 target domains:
1. Persons (build_human_figure)       — SDF smooth-blended anthropometric base + humanoid rig
2. Animals (build_quadruped_animal)   — SDF smooth-blended quadruped + spine/limb/tail rig
3. Birds (build_bird)                 — Fusiform torso + NACA airfoil wings + instanced feathers + wing rig
4. Fish (build_fish)                  — Fusiform loft + ribbed fins + axial UVs + swim morphs + spine rig
5. Furniture (build_designer_armchair)— Ergonomic wood frame + grain-aligned UVs + soft cushions
6. Vehicles (build_sports_coupe)      — Lofted aerodynamic shell + greenhouse + 4 wheel assemblies
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from .geometry import GeometryGroup, IndexedMesh, make_box, make_cylinder, transform_geometry


def transform_geom(geom: IndexedMesh, op: str, arg: object) -> IndexedMesh:
    if op == "move":
        return transform_geometry(geom, "move", {"delta": arg})  # type: ignore[return-value]
    if op == "rotate":
        axis, angle_rad = arg  # type: ignore[misc]
        return transform_geometry(geom, "rotate", {"axis": axis, "angle_rad": angle_rad})  # type: ignore[return-value]
    return transform_geometry(geom, op, arg)  # type: ignore[arg-type,return-value]
from .implicit import (
    compute_sdf_normals,
    extract_sdf_mesh,
    sdf_capsule,
    sdf_ellipsoid,
    sdf_mirror_x,
    sdf_smooth_union,
    sdf_sphere,
    sdf_tube,
)
from .rigging import (
    RiggedAsset,
    bird_skeleton,
    build_rigged_asset,
    compute_swim_wave_morph,
    fish_spine_skeleton,
    humanoid_skeleton,
    quadruped_skeleton,
)
from .surface import (
    loft_rings_closed,
    make_feather_blade,
    make_fin_blade,
    make_fusiform_loft,
    make_swept_wing,
)
from .uv_lod import unwrap_grain_aligned_box_uvs


def _merge_meshes(meshes: Sequence[IndexedMesh], name: str, default_slot: str = "default") -> IndexedMesh:
    """Merge multiple watertight IndexedMesh parts into a single multi-slot IndexedMesh."""
    slot_names: List[str] = []
    v_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    s_parts: List[np.ndarray] = []
    uv_parts: List[np.ndarray] = []
    all_have_uv = all(m.corner_uvs is not None for m in meshes)
    v_offset = 0

    for m in meshes:
        if len(m.vertices) == 0 or len(m.indices) == 0:
            continue
        remap = []
        for sn in (m.slot_names or [default_slot]):
            if sn not in slot_names:
                slot_names.append(sn)
            remap.append(slot_names.index(sn))
        v_parts.append(m.vertices.astype(np.float64))
        i_parts.append(m.indices.astype(np.uint32) + v_offset)
        s_parts.append(np.array([remap[int(s)] for s in m.face_slots], dtype=np.int32))
        if all_have_uv and m.corner_uvs is not None:
            uv_parts.append(m.corner_uvs.astype(np.float32))
        v_offset += len(m.vertices)

    return IndexedMesh(
        vertices=np.vstack(v_parts),
        indices=np.vstack(i_parts),
        face_slots=np.concatenate(s_parts),
        slot_names=slot_names or [default_slot],
        representation="MeshSolid",
        name=name,
        corner_uvs=np.concatenate(uv_parts) if all_have_uv and uv_parts else None,
    )


def build_human_figure(
    height_m: float = 1.75,
    build: float = 1.0,
    resolution: int = 24,
) -> RiggedAsset:
    """Parametric anthropometric human base figure (SDF smooth-blended + 19-joint humanoid rig)."""
    h = float(height_m)
    b = max(0.7, min(1.4, float(build)))
    k = 0.032 * h

    # Core torso, hips, chest, neck, head
    pelvis = sdf_ellipsoid((0.0, 0.0, 0.52 * h), (0.105 * h * b, 0.068 * h * b, 0.075 * h), slot="skin", name="pelvis")
    torso = sdf_capsule((0.0, 0.0, 0.55 * h), (0.0, 0.0, 0.77 * h), 0.088 * h * b, 0.112 * h * b, slot="skin", name="torso")
    neck = sdf_capsule((0.0, 0.0, 0.78 * h), (0.0, 0.0, 0.86 * h), 0.036 * h * b, 0.031 * h, slot="skin", name="neck")
    head = sdf_ellipsoid((0.0, 0.008 * h, 0.925 * h), (0.056 * h, 0.068 * h, 0.076 * h), slot="skin", name="head")

    body = sdf_smooth_union(pelvis, torso, k=k, slot="skin")
    body = sdf_smooth_union(body, neck, k=k * 0.7, slot="skin")
    body = sdf_smooth_union(body, head, k=k * 0.5, slot="skin")

    # Symmetric right-side arm & leg mirrored across X=0 (T-pose for clean skinning)
    arm = sdf_tube(
        [
            (0.11 * h * b, 0.0, 0.79 * h),
            (0.24 * h * b, 0.0, 0.79 * h),
            (0.38 * h * b, 0.0, 0.79 * h),
            (0.46 * h * b, 0.0, 0.79 * h),
        ],
        [0.036 * h * b, 0.029 * h * b, 0.023 * h, 0.017 * h],
        smooth_k=0.015 * h,
        slot="skin",
        name="arm",
    )
    leg = sdf_tube(
        [
            (0.068 * h * b, 0.0, 0.51 * h),
            (0.072 * h * b, 0.0, 0.28 * h),
            (0.072 * h * b, 0.0, 0.045 * h),
        ],
        [0.052 * h * b, 0.038 * h * b, 0.026 * h],
        smooth_k=0.02 * h,
        slot="skin",
        name="leg",
    )
    foot = sdf_capsule(
        (0.072 * h * b, -0.01 * h, 0.028 * h),
        (0.072 * h * b, 0.085 * h, 0.022 * h),
        0.026 * h, 0.020 * h, slot="skin", name="foot",
    )
    limbs = sdf_smooth_union(leg, foot, k=0.018 * h, slot="skin")
    limbs = sdf_smooth_union(limbs, arm, k=0.025 * h, slot="skin")
    full_sdf = sdf_smooth_union(body, sdf_mirror_x(limbs, slot="skin"), k=k * 0.75, slot="skin")

    mesh = extract_sdf_mesh(full_sdf, resolution=resolution, name="human_base_figure")
    an_normals = compute_sdf_normals(full_sdf, mesh.vertices, eps=0.004 * h)
    mesh = unwrap_grain_aligned_box_uvs(mesh, grain_axis="z", tile_size_m=0.6)
    return build_rigged_asset("human_base_figure", mesh, humanoid_skeleton(h), vertex_normals=an_normals)


def build_quadruped_animal(
    body_length_m: float = 0.70,
    hip_height_m: float = 0.36,
    resolution: int = 24,
) -> RiggedAsset:
    """Smooth-blended SDF quadruped animal (fox/wolf proportions) with 15-joint skeleton rig."""
    L = float(body_length_m)
    H = float(hip_height_m)
    k = 0.045 * L

    spine = sdf_tube(
        [
            (0.0, -0.26 * L, H * 0.96),
            (0.0, 0.0, H * 1.00),
            (0.0, 0.24 * L, H * 1.02),
            (0.0, 0.40 * L, H * 1.18),
        ],
        [0.105 * L, 0.118 * L, 0.125 * L, 0.078 * L],
        smooth_k=k,
        slot="fur",
        name="torso",
    )
    head = sdf_ellipsoid((0.0, 0.49 * L, H * 1.24), (0.082 * L, 0.095 * L, 0.075 * L), slot="fur", name="head")
    snout = sdf_capsule((0.0, 0.54 * L, H * 1.21), (0.0, 0.67 * L, H * 1.18), 0.045 * L, 0.022 * L, slot="fur", name="snout")
    ear = sdf_capsule((0.048 * L, 0.46 * L, H * 1.34), (0.068 * L, 0.44 * L, H * 1.50), 0.026 * L, 0.008 * L, slot="fur", name="ear")
    tail = sdf_tube(
        [
            (0.0, -0.28 * L, H * 0.96),
            (0.0, -0.48 * L, H * 0.88),
            (0.0, -0.66 * L, H * 0.72),
        ],
        [0.055 * L, 0.075 * L, 0.028 * L],
        smooth_k=0.03 * L,
        slot="fur",
        name="tail",
    )
    f_leg = sdf_capsule((0.095 * L, 0.24 * L, H * 0.92), (0.095 * L, 0.26 * L, 0.025), 0.042 * L, 0.024 * L, slot="fur", name="f_leg")
    h_leg = sdf_capsule((0.098 * L, -0.22 * L, H * 0.92), (0.098 * L, -0.24 * L, 0.025), 0.050 * L, 0.024 * L, slot="fur", name="h_leg")

    body = sdf_smooth_union(spine, head, k=k * 0.8, slot="fur")
    body = sdf_smooth_union(body, snout, k=k * 0.4, slot="fur")
    body = sdf_smooth_union(body, tail, k=k * 0.8, slot="fur")
    sym = sdf_smooth_union(sdf_smooth_union(f_leg, h_leg, k=0.01, slot="fur"), ear, k=0.005, slot="fur")
    full = sdf_smooth_union(body, sdf_mirror_x(sym, slot="fur"), k=k * 0.65, slot="fur")

    mesh = extract_sdf_mesh(full, resolution=resolution, name="quadruped_fox")
    an_normals = compute_sdf_normals(full, mesh.vertices, eps=0.004 * L)
    mesh = unwrap_grain_aligned_box_uvs(mesh, grain_axis="y", tile_size_m=0.4)
    return build_rigged_asset("quadruped_fox", mesh, quadruped_skeleton(L, H), vertex_normals=an_normals)


def build_bird(
    body_length_m: float = 0.36,
    wing_span_m: float = 0.96,
    feather_count: int = 8,
) -> RiggedAsset:
    """Streamlined bird with fusiform keel torso, NACA airfoil wings, instanced feather arrays, and wing-fold rig."""
    L = float(body_length_m)
    half_span = float(wing_span_m) * 0.5

    torso = make_fusiform_loft(length=L, max_width=0.28 * L, max_height=0.30 * L, stations=12, radial_segs=14, slot="plumage", name="torso")
    head = transform_geom(make_fusiform_loft(length=0.28 * L, max_width=0.18 * L, max_height=0.18 * L, stations=8, radial_segs=12, slot="plumage", name="head"), "move", (0.0, 0.52 * L, 0.08 * L))
    beak = transform_geom(make_fin_blade(base_length=0.06 * L, height=0.11 * L, thickness=0.025 * L, sweep=0.01 * L, slot="beak", name="beak"), "rotate", ((1.0, 0.0, 0.0), -math.pi * 0.55))
    beak = transform_geom(beak, "move", (0.0, 0.65 * L, 0.075 * L))

    wing_r = transform_geom(make_swept_wing(span=half_span, root_chord=0.42 * L, tip_chord=0.16 * L, sweep_back=0.30 * L, dihedral=0.08 * L, side=1, slot="feather", name="wing_R"), "move", (0.08 * L, 0.14 * L, 0.04 * L))
    wing_l = transform_geom(make_swept_wing(span=half_span, root_chord=0.42 * L, tip_chord=0.16 * L, sweep_back=0.30 * L, dihedral=0.08 * L, side=-1, slot="feather", name="wing_L"), "move", (-0.08 * L, 0.14 * L, 0.04 * L))

    parts: List[IndexedMesh] = [torso, head, beak, wing_r, wing_l]

    # Spline-driven instanced feather array along both wing trailing edges
    n_f = max(4, int(feather_count))
    for side in (1.0, -1.0):
        for i in range(n_f):
            u = 0.22 + 0.72 * (i / float(max(1, n_f - 1)))
            f_len = L * (0.36 + 0.24 * math.sin(u * math.pi))
            blade = make_feather_blade(length=f_len, width=0.048 * L, thickness=0.006 * L, camber=0.012 * L, slot="feather", name=f"feather_{'R' if side > 0 else 'L'}_{i}")
            # Point backward along -Y with subtle radial splay
            blade = transform_geom(blade, "rotate", ((0.0, 0.0, 1.0), math.pi + side * (-0.18 - 0.35 * u)))
            x_p = side * (0.08 * L + half_span * u)
            y_p = 0.14 * L - 0.30 * L * (u**1.3) - 0.08 * L
            z_p = 0.04 * L + 0.08 * L * math.sin(u * math.pi * 0.6)
            parts.append(transform_geom(blade, "move", (x_p, y_p, z_p)))

    # Tail fan
    for i in range(5):
        ang = (i - 2) * 0.16
        tf = make_feather_blade(length=0.45 * L, width=0.055 * L, thickness=0.006 * L, camber=0.008 * L, slot="feather", name=f"tail_{i}")
        tf = transform_geom(tf, "rotate", ((0.0, 0.0, 1.0), math.pi + ang))
        parts.append(transform_geom(tf, "move", (0.0, -0.44 * L, 0.0)))

    merged = _merge_meshes(parts, name="falcon_bird", default_slot="plumage")
    return build_rigged_asset("falcon_bird", merged, bird_skeleton(L, float(wing_span_m)))


def build_fish(
    length_m: float = 0.60,
    body_height_m: float = 0.14,
) -> RiggedAsset:
    """Streamlined fusiform fish with ribbed fins, axial scale UVs, spine rig, and swim morph targets."""
    L = float(length_m)
    H = float(body_height_m)
    W = H * 0.55

    body = make_fusiform_loft(length=L, max_width=W, max_height=H, stations=16, radial_segs=18, slot="scales", name="fish_body")
    dorsal = transform_geom(
        make_fin_blade(base_length=0.30 * L, height=0.52 * H, thickness=0.012 * H, sweep=0.08 * L, slot="fin", name="dorsal_fin"),
        "move", (0.0, 0.02 * L, 0.36 * H),
    )
    caudal_up = transform_geom(
        make_fin_blade(base_length=0.14 * L, height=0.72 * H, thickness=0.014 * H, sweep=0.10 * L, slot="fin", name="caudal_up"),
        "rotate", ((1.0, 0.0, 0.0), -0.95),
    )
    caudal_up = transform_geom(caudal_up, "move", (0.0, -0.47 * L, 0.01 * H))
    caudal_lo = transform_geom(
        make_fin_blade(base_length=0.14 * L, height=0.72 * H, thickness=0.014 * H, sweep=0.10 * L, slot="fin", name="caudal_lo"),
        "rotate", ((1.0, 0.0, 0.0), -math.pi + 0.95),
    )
    caudal_lo = transform_geom(caudal_lo, "move", (0.0, -0.47 * L, -0.01 * H))

    pect_r = transform_geom(
        make_fin_blade(base_length=0.10 * L, height=0.22 * L, thickness=0.010 * H, sweep=0.06 * L, slot="fin", name="pect_R"),
        "rotate", ((0.0, 1.0, 0.0), 1.25),
    )
    pect_r = transform_geom(pect_r, "move", (0.42 * W, 0.22 * L, -0.16 * H))
    pect_l = transform_geom(
        make_fin_blade(base_length=0.10 * L, height=0.22 * L, thickness=0.010 * H, sweep=0.06 * L, slot="fin", name="pect_L"),
        "rotate", ((0.0, 1.0, 0.0), -1.25),
    )
    pect_l = transform_geom(pect_l, "move", (-0.42 * W, 0.22 * L, -0.16 * H))

    merged = _merge_meshes([body, dorsal, caudal_up, caudal_lo, pect_r, pect_l], name="salmon_fish", default_slot="scales")
    morphs = [
        compute_swim_wave_morph(merged.vertices, amplitude_m=0.08 * L, cycles=0.85, name="swim_left"),
        compute_swim_wave_morph(merged.vertices, amplitude_m=-0.08 * L, cycles=0.85, name="swim_right"),
    ]
    return build_rigged_asset("salmon_fish", merged, fish_spine_skeleton(L, segments=6), morph_targets=morphs)


def build_designer_armchair(
    width_m: float = 0.76,
    depth_m: float = 0.80,
    height_m: float = 0.82,
) -> GeometryGroup:
    """Ergonomic designer armchair with grain-aligned wood frame UVs and upholstered cushions."""
    W, D, H = float(width_m), float(depth_m), float(height_m)
    leg_t = 0.045
    seat_z = 0.36
    parts: List[IndexedMesh] = []

    def wood_part(x: float, y: float, z: float, tx: float, ty: float, tz: float, name: str) -> IndexedMesh:
        m = make_box(x, y, z, slot="walnut")
        m.name = name
        m = unwrap_grain_aligned_box_uvs(m, grain_axis="auto", tile_size_m=0.5)
        return transform_geom(m, "move", (tx, ty, tz))

    # 4 legs + side rails + armrests
    for sx in (-1.0, 1.0):
        lx = sx * (W * 0.5 - leg_t * 0.5)
        parts.append(wood_part(leg_t, leg_t, 0.60, lx, D * 0.5 - leg_t * 0.5, 0.30, f"front_leg_{'R' if sx > 0 else 'L'}"))
        parts.append(wood_part(leg_t, leg_t, H * 0.92, lx, -D * 0.5 + leg_t * 0.5, H * 0.46, f"back_leg_{'R' if sx > 0 else 'L'}"))
        parts.append(wood_part(leg_t, D - leg_t, 0.055, lx, 0.0, seat_z - 0.028, f"side_rail_{'R' if sx > 0 else 'L'}"))
        parts.append(wood_part(0.065, D, 0.036, lx, 0.0, 0.60, f"armrest_{'R' if sx > 0 else 'L'}"))

    parts.append(wood_part(W - 2 * leg_t, 0.05, 0.055, 0.0, D * 0.5 - 0.04, seat_z - 0.028, "front_rail"))
    parts.append(wood_part(W - 2 * leg_t, 0.05, 0.055, 0.0, -D * 0.5 + 0.04, seat_z - 0.028, "back_rail"))

    # Soft rounded seat & back cushions (smooth SDF-extracted!)
    seat_sdf = sdf_smooth_union(
        sdf_ellipsoid((0.0, 0.03, seat_z + 0.065), ((W - 0.12) * 0.5, (D - 0.16) * 0.5, 0.075), slot="fabric"),
        sdf_ellipsoid((0.0, 0.03, seat_z + 0.055), ((W - 0.10) * 0.5, (D - 0.14) * 0.5, 0.055), slot="fabric"),
        k=0.03, slot="fabric",
    )
    seat = unwrap_grain_aligned_box_uvs(extract_sdf_mesh(seat_sdf, resolution=16, name="seat_cushion"), grain_axis="x", tile_size_m=0.4)
    back_sdf = sdf_ellipsoid((0.0, -D * 0.34, seat_z + 0.28), ((W - 0.12) * 0.5, 0.085, 0.23), slot="fabric")
    back = unwrap_grain_aligned_box_uvs(extract_sdf_mesh(back_sdf, resolution=16, name="back_cushion"), grain_axis="x", tile_size_m=0.4)
    parts.extend([seat, back])

    return GeometryGroup(children=parts, name="designer_armchair")


def build_sports_coupe(
    length_m: float = 4.40,
    width_m: float = 1.92,
    height_m: float = 1.28,
) -> GeometryGroup:
    """Lofted aerodynamic sports coupe shell with cabin greenhouse and 4 wheel assemblies."""
    L, W, H = float(length_m), float(width_m), float(height_m)
    segs = 14
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)

    # Multi-station coupe fuselage profile (front +Y, rear -Y)
    station_specs = [
        (0.50 * L, 0.36 * W, 0.14 * H, 0.32 * H),
        (0.42 * L, 0.46 * W, 0.22 * H, 0.42 * H),
        (0.22 * L, 0.49 * W, 0.24 * H, 0.48 * H),
        (0.02 * L, 0.49 * W, 0.36 * H, 0.62 * H),
        (-0.20 * L, 0.49 * W, 0.34 * H, 0.60 * H),
        (-0.40 * L, 0.47 * W, 0.26 * H, 0.50 * H),
        (-0.50 * L, 0.40 * W, 0.20 * H, 0.42 * H),
    ]
    rings = []
    for y, rx, rz, zc in station_specs:
        # Slightly flatter underbody for realistic stance
        zz = zc + rz * np.sin(angles)
        zz = np.maximum(zz, 0.18 * H)
        xx = rx * np.cos(angles)
        rings.append(np.column_stack((xx, np.full(segs, y), zz)))

    chassis = loft_rings_closed(rings, slot="paint_red", name="coupe_body")

    # Cabin greenhouse loft
    cab_specs = [
        (0.18 * L, 0.38 * W, 0.16 * H, 0.64 * H),
        (0.04 * L, 0.36 * W, 0.22 * H, 0.78 * H),
        (-0.16 * L, 0.35 * W, 0.20 * H, 0.74 * H),
        (-0.34 * L, 0.32 * W, 0.12 * H, 0.62 * H),
    ]
    cab_rings = [
        np.column_stack((rx * np.cos(angles), np.full(segs, y), zc + rz * np.sin(angles)))
        for y, rx, rz, zc in cab_specs
    ]
    cabin = loft_rings_closed(cab_rings, slot="glass", name="coupe_greenhouse")

    parts: List[IndexedMesh] = [chassis, cabin]

    # 4 wheel assemblies (rubber tire + alloy rim) oriented along X axle
    wheel_r = 0.27 * H
    wheel_w = 0.24
    wb_front = 0.30 * L
    wb_rear = -0.30 * L
    track_x = 0.46 * W
    for label, wy in (("F", wb_front), ("R", wb_rear)):
        for side, sx in (("L", -1.0), ("R", 1.0)):
            tire = make_cylinder(wheel_r, wheel_w, segments=24, slot="rubber")
            tire.name = f"wheel_{label}{side}"
            tire = unwrap_grain_aligned_box_uvs(tire, grain_axis="z", tile_size_m=0.4)
            tire = transform_geom(tire, "rotate", ((0.0, 1.0, 0.0), math.pi * 0.5))
            tire = transform_geom(tire, "move", (sx * track_x, wy, wheel_r))
            parts.append(tire)

    return GeometryGroup(children=parts, name="sports_coupe")

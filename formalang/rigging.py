"""FormaLang Rigging, Skinning & Morph Target Contract (FormaRig -> Kine).

Provides skeleton hierarchies, normalized 4-influence skin weight computation, inverse bind
matrices, sinusoidal/articulated morph targets, and a spec-compliant glTF 2.0 (.glb) exporter
emitting real `skins`, `JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, and `targets`.

All internal coordinates are canonical right-handed Z-up SI metres; conversion to glTF Y-up
`(x, y, z) -> (x, z, -y)` is applied once consistently across geometry, joints, IBMs, and morphs.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .diagnostics import GeometryError
from .export import _pad4, z_up_to_y_up
from .geometry import IndexedMesh


@dataclass(frozen=True)
class Joint:
    name: str
    parent: int  # -1 for root joint
    position_m: Tuple[float, float, float]  # World-space rest position in canonical Z-up metres
    ik_role: str = ""
    rotation_limits_deg: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class MorphTarget:
    name: str
    position_deltas: np.ndarray  # (V, 3) float64 in canonical Z-up metres


@dataclass
class RiggedAsset:
    name: str
    mesh: IndexedMesh
    joints: List[Joint]
    skin_joints: np.ndarray  # (V, 4) uint16
    skin_weights: np.ndarray  # (V, 4) float32, rows sum to 1.0
    morph_targets: List[MorphTarget] = field(default_factory=list)
    vertex_normals: Optional[np.ndarray] = None  # (V, 3) float64 analytical normals in Z-up
    skinning_mode: str = "dqs"  # "dqs" (dual-quaternion) | "lbs" (linear blend skinning)


# --- Standard Anatomical Skeleton Templates (Z-up, +Y forward, SI metres) ---

def humanoid_skeleton(height_m: float = 1.75) -> List[Joint]:
    h = float(height_m)
    if h <= 0.1:
        raise GeometryError("E3601", f"humanoid_skeleton height must be > 0.1m, got {h}")
    return [
        Joint("pelvis", -1, (0.0, 0.0, 0.53 * h), ik_role="root"),
        Joint("spine", 0, (0.0, 0.0, 0.62 * h), ik_role="spine"),
        Joint("chest", 1, (0.0, 0.0, 0.76 * h), ik_role="chest"),
        Joint("neck", 2, (0.0, 0.0, 0.84 * h), ik_role="neck"),
        Joint("head", 3, (0.0, 0.0, 0.91 * h), ik_role="head"),
        Joint("shoulder_L", 2, (-0.11 * h, 0.0, 0.81 * h), ik_role="clavicle_L"),
        Joint("upper_arm_L", 5, (-0.19 * h, 0.0, 0.80 * h), ik_role="arm_L"),
        Joint("forearm_L", 6, (-0.33 * h, 0.0, 0.79 * h), ik_role="elbow_L"),
        Joint("hand_L", 7, (-0.46 * h, 0.0, 0.79 * h), ik_role="hand_L"),
        Joint("shoulder_R", 2, (0.11 * h, 0.0, 0.81 * h), ik_role="clavicle_R"),
        Joint("upper_arm_R", 9, (0.19 * h, 0.0, 0.80 * h), ik_role="arm_R"),
        Joint("forearm_R", 10, (0.33 * h, 0.0, 0.79 * h), ik_role="elbow_R"),
        Joint("hand_R", 11, (0.46 * h, 0.0, 0.79 * h), ik_role="hand_R"),
        Joint("thigh_L", 0, (-0.095 * h, 0.0, 0.50 * h), ik_role="hip_L"),
        Joint("shin_L", 13, (-0.095 * h, 0.0, 0.27 * h), ik_role="knee_L"),
        Joint("foot_L", 14, (-0.095 * h, 0.0, 0.04 * h), ik_role="foot_L"),
        Joint("thigh_R", 0, (0.095 * h, 0.0, 0.50 * h), ik_role="hip_R"),
        Joint("shin_R", 16, (0.095 * h, 0.0, 0.27 * h), ik_role="knee_R"),
        Joint("foot_R", 17, (0.095 * h, 0.0, 0.04 * h), ik_role="foot_R"),
    ]


def quadruped_skeleton(body_length_m: float = 0.70, hip_height_m: float = 0.36) -> List[Joint]:
    L = float(body_length_m)
    H = float(hip_height_m)
    return [
        Joint("root", -1, (0.0, 0.0, H), ik_role="root"),
        Joint("spine", 0, (0.0, 0.14 * L, H * 1.02), ik_role="spine"),
        Joint("chest", 1, (0.0, 0.30 * L, H * 1.00), ik_role="chest"),
        Joint("neck", 2, (0.0, 0.42 * L, H * 1.15), ik_role="neck"),
        Joint("head", 3, (0.0, 0.52 * L, H * 1.24), ik_role="head"),
        Joint("tail_1", 0, (0.0, -0.22 * L, H * 0.96), ik_role="tail"),
        Joint("tail_2", 5, (0.0, -0.45 * L, H * 0.85), ik_role="tail_tip"),
        Joint("front_leg_L", 2, (-0.11 * L, 0.28 * L, H * 0.86), ik_role="leg_FL"),
        Joint("front_paw_L", 7, (-0.11 * L, 0.28 * L, 0.02), ik_role="paw_FL"),
        Joint("front_leg_R", 2, (0.11 * L, 0.28 * L, H * 0.86), ik_role="leg_FR"),
        Joint("front_paw_R", 9, (0.11 * L, 0.28 * L, 0.02), ik_role="paw_FR"),
        Joint("hind_leg_L", 0, (-0.11 * L, -0.20 * L, H * 0.86), ik_role="leg_BL"),
        Joint("hind_paw_L", 11, (-0.11 * L, -0.20 * L, 0.02), ik_role="paw_BL"),
        Joint("hind_leg_R", 0, (0.11 * L, -0.20 * L, H * 0.86), ik_role="leg_BR"),
        Joint("hind_paw_R", 13, (0.11 * L, -0.20 * L, 0.02), ik_role="paw_BR"),
    ]


def bird_skeleton(body_length_m: float = 0.36, wing_span_m: float = 0.96) -> List[Joint]:
    L = float(body_length_m)
    S = float(wing_span_m) * 0.5
    return [
        Joint("pelvis", -1, (0.0, -0.05 * L, 0.0), ik_role="root"),
        Joint("chest", 0, (0.0, 0.16 * L, 0.02 * L), ik_role="chest"),
        Joint("neck", 1, (0.0, 0.34 * L, 0.06 * L), ik_role="neck"),
        Joint("head", 2, (0.0, 0.44 * L, 0.08 * L), ik_role="head"),
        Joint("tail_fan", 0, (0.0, -0.35 * L, -0.01 * L), ik_role="tail"),
        Joint("wing_shoulder_L", 1, (-0.10 * S, 0.16 * L, 0.04 * L), ik_role="wing_L_root"),
        Joint("wing_elbow_L", 5, (-0.48 * S, 0.08 * L, 0.06 * L), ik_role="wing_L_mid"),
        Joint("wing_wrist_L", 6, (-0.88 * S, -0.06 * L, 0.07 * L), ik_role="wing_L_tip"),
        Joint("wing_shoulder_R", 1, (0.10 * S, 0.16 * L, 0.04 * L), ik_role="wing_R_root"),
        Joint("wing_elbow_R", 8, (0.48 * S, 0.08 * L, 0.06 * L), ik_role="wing_R_mid"),
        Joint("wing_wrist_R", 9, (0.88 * S, -0.06 * L, 0.07 * L), ik_role="wing_R_tip"),
    ]


def fish_spine_skeleton(length_m: float = 0.60, segments: int = 6) -> List[Joint]:
    segs = max(3, int(segments))
    L = float(length_m)
    joints: List[Joint] = []
    for i in range(segs):
        u = i / float(segs - 1)
        y = (0.42 - 0.92 * u) * L  # Head (+Y) -> tail (-Y)
        role = "head" if i == 0 else ("caudal" if i == segs - 1 else f"spine_{i}")
        joints.append(Joint(name=role, parent=i - 1, position_m=(0.0, y, 0.0), ik_role=role))
    return joints


# --- Skin Weighting & Morph Target Generators ---

def compute_distance_skin_weights(
    vertices: np.ndarray,
    joints: Sequence[Joint],
    falloff_power: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized 4-influence (JOINTS_0 uint16, WEIGHTS_0 float32) weights via inverse-distance falloff."""
    verts = np.asarray(vertices, dtype=np.float64)
    nv = len(verts)
    nj = len(joints)
    if nv == 0 or nj == 0:
        return np.zeros((nv, 4), dtype=np.uint16), np.zeros((nv, 4), dtype=np.float32)

    jpos = np.array([j.position_m for j in joints], dtype=np.float64)  # (J, 3)
    diff = verts[:, None, :] - jpos[None, :, :]  # (V, J, 3)
    dists = np.linalg.norm(diff, axis=2)  # (V, J)

    k = min(4, nj)
    top_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
    top_d = np.take_along_axis(dists, top_idx, axis=1)
    # Sort the top-k influences deterministically by distance
    order = np.argsort(top_d, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_d = np.take_along_axis(top_d, order, axis=1)

    raw_w = 1.0 / np.maximum(top_d, 1e-4) ** float(falloff_power)
    w_sum = np.sum(raw_w, axis=1, keepdims=True)
    norm_w = raw_w / np.maximum(w_sum, 1e-12)

    joints_out = np.zeros((nv, 4), dtype=np.uint16)
    weights_out = np.zeros((nv, 4), dtype=np.float32)
    joints_out[:, :k] = top_idx.astype(np.uint16)
    weights_out[:, :k] = norm_w.astype(np.float32)
    # Enforce exact float32 normalization on primary bone
    weights_out[:, 0] += 1.0 - np.sum(weights_out, axis=1)
    return joints_out, weights_out


def compute_swim_wave_morph(
    vertices: np.ndarray,
    amplitude_m: float = 0.045,
    cycles: float = 0.85,
    name: str = "swim_left",
) -> MorphTarget:
    """Create a smooth lateral (+X) swimming wave morph target anchored at the head (+Y) and peaking at the tail (-Y)."""
    v = np.asarray(vertices, dtype=np.float64)
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    span = max(y_max - y_min, 1e-6)
    u = np.clip((y_max - v[:, 1]) / span, 0.0, 1.0)  # 0 at head, 1 at tail
    env = u**1.6
    dx = float(amplitude_m) * env * np.sin(u * 2.0 * math.pi * float(cycles))
    deltas = np.zeros_like(v)
    deltas[:, 0] = dx
    return MorphTarget(name=name, position_deltas=deltas)


def build_rigged_asset(
    name: str,
    mesh: IndexedMesh,
    joints: List[Joint],
    morph_targets: Optional[List[MorphTarget]] = None,
    vertex_normals: Optional[np.ndarray] = None,
    skinning_mode: str = "dqs",
) -> RiggedAsset:
    j_idx, w_val = compute_distance_skin_weights(mesh.vertices, joints)
    return RiggedAsset(
        name=name,
        mesh=mesh,
        joints=joints,
        skin_joints=j_idx,
        skin_weights=w_val,
        morph_targets=list(morph_targets or []),
        vertex_normals=vertex_normals,
        skinning_mode=skinning_mode,
    )


# --- glTF 2.0 Rigged GLB Exporter (skins + JOINTS_0 + WEIGHTS_0 + morph targets) ---

def export_rigged_glb(asset: RiggedAsset, out_path: Path) -> Path:
    """Export a RiggedAsset as a valid glTF 2.0 binary (.glb) with skeleton skinning and morph targets."""
    mesh = asset.mesh
    if len(mesh.vertices) == 0 or len(mesh.indices) == 0:
        raise GeometryError("E3605", "Cannot export rigged GLB: mesh is empty")

    # Convert positions once Z-up -> Y-up
    pos_yup = z_up_to_y_up(mesh.vertices).astype(np.float32)
    idx_u32 = np.ascontiguousarray(mesh.indices.ravel(), dtype=np.uint32)
    j0 = np.ascontiguousarray(asset.skin_joints, dtype=np.uint16)
    w0 = np.ascontiguousarray(asset.skin_weights, dtype=np.float32)

    # Use analytical SDF normals when provided (smoother organic shading), else area-weighted face normals
    if asset.vertex_normals is not None and asset.vertex_normals.shape == mesh.vertices.shape:
        n_yup64 = z_up_to_y_up(asset.vertex_normals)
        nlen = np.linalg.norm(n_yup64, axis=1, keepdims=True)
        nrm_yup = np.where(nlen > 1e-12, n_yup64 / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0])).astype(np.float32)
    else:
        v_nrm = np.zeros_like(pos_yup, dtype=np.float64)
        tris = mesh.indices.astype(np.int64)
        p64 = z_up_to_y_up(mesh.vertices)
        fn = np.cross(p64[tris[:, 1]] - p64[tris[:, 0]], p64[tris[:, 2]] - p64[tris[:, 0]])
        for k in range(3):
            np.add.at(v_nrm, tris[:, k], fn)
        nlen = np.linalg.norm(v_nrm, axis=1, keepdims=True)
        nrm_yup = np.where(nlen > 1e-12, v_nrm / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0])).astype(np.float32)

    bin_chunks: List[bytes] = []
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    cur_offset = 0

    def add_bv(raw: bytes, target: Optional[int] = None) -> int:
        nonlocal cur_offset
        padded = _pad4(raw, b"\x00")
        bv_idx = len(buffer_views)
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": cur_offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_chunks.append(padded)
        cur_offset += len(padded)
        return bv_idx

    def add_acc(
        bv_idx: int,
        comp_type: int,
        count: int,
        acc_type: str,
        mn: Optional[List[float]] = None,
        mx: Optional[List[float]] = None,
    ) -> int:
        acc_idx = len(accessors)
        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if mn is not None:
            acc["min"] = mn
        if mx is not None:
            acc["max"] = mx
        accessors.append(acc)
        return acc_idx

    bv_pos = add_bv(pos_yup.tobytes(), target=34962)
    acc_pos = add_acc(
        bv_pos, 5126, len(pos_yup), "VEC3",
        mn=[float(x) for x in pos_yup.min(axis=0)],
        mx=[float(x) for x in pos_yup.max(axis=0)],
    )
    bv_nrm = add_bv(nrm_yup.tobytes(), target=34962)
    acc_nrm = add_acc(bv_nrm, 5126, len(nrm_yup), "VEC3")

    bv_j0 = add_bv(j0.tobytes(), target=34962)
    acc_j0 = add_acc(bv_j0, 5123, len(j0), "VEC4")
    bv_w0 = add_bv(w0.tobytes(), target=34962)
    acc_w0 = add_acc(bv_w0, 5126, len(w0), "VEC4")

    bv_idx = add_bv(idx_u32.tobytes(), target=34963)
    acc_idx = add_acc(bv_idx, 5125, len(idx_u32), "SCALAR")

    # Morph targets (deltas converted Z-up -> Y-up)
    targets_gltf: List[Dict[str, int]] = []
    target_names: List[str] = []
    for mt in asset.morph_targets:
        d_yup = z_up_to_y_up(mt.position_deltas).astype(np.float32)
        bv_d = add_bv(d_yup.tobytes(), target=34962)
        acc_d = add_acc(
            bv_d, 5126, len(d_yup), "VEC3",
            mn=[float(x) for x in d_yup.min(axis=0)],
            mx=[float(x) for x in d_yup.max(axis=0)],
        )
        targets_gltf.append({"POSITION": acc_d})
        target_names.append(mt.name)

    # Joint nodes & column-major inverse bind matrices in Y-up
    joint_pos_yup = [
        z_up_to_y_up(np.array([j.position_m], dtype=np.float64))[0]
        for j in asset.joints
    ]
    ibm_mats = np.zeros((len(asset.joints), 4, 4), dtype=np.float32)
    for i, jp in enumerate(joint_pos_yup):
        # Column-major translation matrix inverse: last column is -jp; Fortran order for glTF
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = float(-jp[0])
        m[1, 3] = float(-jp[1])
        m[2, 3] = float(-jp[2])
        ibm_mats[i] = m.T  # transpose so C-contiguous bytes equal column-major 4x4

    bv_ibm = add_bv(ibm_mats.tobytes())
    acc_ibm = add_acc(bv_ibm, 5126, len(asset.joints), "MAT4")

    # Node 0: skinned mesh node; Nodes 1..J: joint hierarchy
    mesh_node_idx = 0
    joint_node_indices = [1 + i for i in range(len(asset.joints))]
    nodes: List[Dict[str, Any]] = [
        {"name": asset.name, "mesh": 0, "skin": 0},
    ]
    root_joint_node = joint_node_indices[0]
    children_map: Dict[int, List[int]] = {i: [] for i in range(len(asset.joints))}
    for i, j in enumerate(asset.joints):
        if j.parent >= 0:
            children_map[j.parent].append(joint_node_indices[i])
        else:
            root_joint_node = joint_node_indices[i]

    for i, j in enumerate(asset.joints):
        if j.parent >= 0:
            rel = joint_pos_yup[i] - joint_pos_yup[j.parent]
        else:
            rel = joint_pos_yup[i]
        node_obj: Dict[str, Any] = {
            "name": j.name,
            "translation": [float(rel[0]), float(rel[1]), float(rel[2])],
        }
        if children_map[i]:
            node_obj["children"] = children_map[i]
        if j.ik_role or j.rotation_limits_deg is not None:
            ex: Dict[str, Any] = {}
            if j.ik_role:
                ex["ik_role"] = j.ik_role
            if j.rotation_limits_deg is not None:
                ex["rotation_limits_deg"] = [float(j.rotation_limits_deg[0]), float(j.rotation_limits_deg[1])]
            node_obj["extras"] = ex
        nodes.append(node_obj)

    prim: Dict[str, Any] = {
        "attributes": {
            "POSITION": acc_pos,
            "NORMAL": acc_nrm,
            "JOINTS_0": acc_j0,
            "WEIGHTS_0": acc_w0,
        },
        "indices": acc_idx,
    }
    if targets_gltf:
        prim["targets"] = targets_gltf

    gltf_mesh: Dict[str, Any] = {"name": asset.name, "primitives": [prim]}
    if targets_gltf:
        gltf_mesh["weights"] = [0.0] * len(targets_gltf)
        gltf_mesh["extras"] = {"targetNames": target_names}

    gltf: Dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "FormaLang v1.2.0 FormaRig",
            "extras": {
                "kine_contract": "omega.kine.rig/1.1",
                "skinning_mode": asset.skinning_mode,
                "source_up": "Z",
                "delivery_up": "Y",
            },
        },
        "scene": 0,
        "scenes": [{"nodes": [mesh_node_idx, root_joint_node]}],
        "nodes": nodes,
        "meshes": [gltf_mesh],
        "skins": [
            {
                "name": f"{asset.name}_skin",
                "skeleton": root_joint_node,
                "joints": joint_node_indices,
                "inverseBindMatrices": acc_ibm,
            }
        ],
        "buffers": [{"byteLength": cur_offset}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + chunk0 + chunk1)
    return out_path

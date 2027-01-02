"""GLB (glTF 2.0 with TEXCOORD_0 UVs), Asset Manifest with sockets, OBJ, STL, and .formapack packager/validator."""

from __future__ import annotations

import hashlib
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .diagnostics import GeometryError, SecurityIOError
from .eval import EvaluationReport
from .geometry import IndexedMesh, collect_meshes

ASSET_MANIFEST_SCHEMA = "omega.geometry.asset/0.1"
FORMAPACK_SCHEMA = "forma.pack/0.2"
MAX_PACK_UNCOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MB anti-zip-bomb cap

SLOT_PALETTE: Dict[str, Tuple[float, float, float, float]] = {
    "wood": (0.64, 0.45, 0.27, 1.0),
    "oak": (0.68, 0.50, 0.31, 1.0),
    "walnut": (0.38, 0.24, 0.14, 1.0),
    "pine": (0.82, 0.69, 0.48, 1.0),
    "plywood": (0.76, 0.63, 0.44, 1.0),
    "fabric": (0.32, 0.39, 0.46, 1.0),
    "leather": (0.46, 0.25, 0.13, 1.0),
    "marble": (0.91, 0.90, 0.87, 1.0),
    "steel": (0.72, 0.75, 0.79, 1.0),
    "aluminum": (0.80, 0.82, 0.85, 1.0),
    "brass": (0.82, 0.66, 0.30, 1.0),
    "glass": (0.65, 0.84, 0.92, 0.75),
    "plastic": (0.28, 0.52, 0.78, 1.0),
    "terrain": (0.42, 0.56, 0.36, 1.0),
    "default": (0.74, 0.76, 0.79, 1.0),
}


def _slot_color(slot_name: str) -> List[float]:
    key = slot_name.lower()
    if key in SLOT_PALETTE:
        return list(SLOT_PALETTE[key])
    h = sum(ord(c) * (i + 1) for i, c in enumerate(key)) % 360
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(h / 360.0, 0.35, 0.78)
    return [round(r, 4), round(g, 4), round(b, 4), 1.0]


def z_up_to_y_up(pts: np.ndarray) -> np.ndarray:
    """Single documented right-handed Z-up -> Y-up transform: (x, y, z) -> (x, z, -y)."""
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


def _unroll_flat_shaded(mesh: IndexedMesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    verts_y = z_up_to_y_up(mesh.vertices)
    tris = mesh.indices
    v0 = verts_y[tris[:, 0]]
    v1 = verts_y[tris[:, 1]]
    v2 = verts_y[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(face_n, axis=1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    face_n = face_n / norms

    n_tris = len(tris)
    positions = np.empty((n_tris * 3, 3), dtype=np.float32)
    positions[0::3] = v0.astype(np.float32)
    positions[1::3] = v1.astype(np.float32)
    positions[2::3] = v2.astype(np.float32)

    normals = np.repeat(face_n.astype(np.float32), 3, axis=0)
    indices = np.arange(n_tris * 3, dtype=np.uint32)
    uvs = mesh.corner_uvs.reshape(n_tris * 3, 2).astype(np.float32) if mesh.corner_uvs is not None else None
    return positions, normals, indices, uvs


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def export_glb(report: EvaluationReport, out_path: Path, write_manifest: bool = True) -> Tuple[Path, Path | None]:
    meshes = collect_meshes(report.output)
    if not meshes:
        raise GeometryError("E3070", "Cannot export GLB: model produced no meshes", operation="export_glb")

    bin_chunks: List[bytes] = []
    bin_offset = 0
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    gltf_meshes: List[Dict[str, Any]] = []
    gltf_nodes: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    mat_index_by_slot: Dict[str, int] = {}
    manifest_nodes: List[Dict[str, Any]] = []

    def append_buffer(raw: bytes, target: int) -> int:
        nonlocal bin_offset
        padded = _pad4(raw, b"\x00")
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": bin_offset, "byteLength": len(raw), "target": target})
        bin_chunks.append(padded)
        bin_offset += len(padded)
        return bv_idx

    for idx, mesh in enumerate(meshes):
        slot = mesh.slot_names[0] if mesh.slot_names else "default"
        if slot not in mat_index_by_slot:
            mat_index_by_slot[slot] = len(materials)
            color = _slot_color(slot)
            metallic = 0.85 if slot.lower() in ("steel", "aluminum", "brass") else 0.05
            roughness = 0.35 if metallic > 0.5 else 0.65
            materials.append(
                {
                    "name": slot,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": color,
                        "metallicFactor": metallic,
                        "roughnessFactor": roughness,
                    },
                }
            )

        positions, normals, indices, uvs = _unroll_flat_shaded(mesh)
        pos_bv = append_buffer(positions.tobytes(), 34962)
        norm_bv = append_buffer(normals.tobytes(), 34962)
        idx_bv = append_buffer(indices.tobytes(), 34963)

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": int(len(positions)),
                "type": "VEC3",
                "min": [float(x) for x in positions.min(axis=0)],
                "max": [float(x) for x in positions.max(axis=0)],
            }
        )
        norm_acc = len(accessors)
        accessors.append({"bufferView": norm_bv, "componentType": 5126, "count": int(len(normals)), "type": "VEC3"})

        attrs: Dict[str, int] = {"POSITION": pos_acc, "NORMAL": norm_acc}
        if uvs is not None:
            uv_bv = append_buffer(uvs.tobytes(), 34962)
            uv_acc = len(accessors)
            accessors.append({"bufferView": uv_bv, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"})
            attrs["TEXCOORD_0"] = uv_acc

        idx_acc = len(accessors)
        accessors.append({"bufferView": idx_bv, "componentType": 5125, "count": int(len(indices)), "type": "SCALAR"})

        mesh_name = mesh.name or f"part_{idx}"
        mesh_idx = len(gltf_meshes)
        gltf_meshes.append(
            {
                "name": mesh_name,
                "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_index_by_slot[slot], "mode": 4}],
            }
        )
        gltf_nodes.append(
            {
                "name": mesh_name,
                "mesh": mesh_idx,
                "extras": {"stable_id": mesh.stable_id, "material_slot": slot},
            }
        )
        manifest_nodes.append(
            {
                "id": mesh.stable_id,
                "node_name": mesh_name,
                "material_slot": slot,
                "triangles": int(len(mesh.indices)),
                "has_uvs": uvs is not None,
            }
        )

    bin_blob = b"".join(bin_chunks)
    gltf_doc = {
        "asset": {"version": "2.0", "generator": "FormaLang 0.2.0 (Omega Geometry SDK)"},
        "scene": 0,
        "scenes": [{"name": report.fir.model_name, "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = _pad4(json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_blob, b"\x00")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + json_chunk + bin_chunk)

    manifest_path: Path | None = None
    if write_manifest:
        bmin_z = np.array([report.bounds_min], dtype=np.float64)
        bmax_z = np.array([report.bounds_max], dtype=np.float64)
        corners_z = np.array(
            [[x, y, z] for x in (bmin_z[0, 0], bmax_z[0, 0]) for y in (bmin_z[0, 1], bmax_z[0, 1]) for z in (bmin_z[0, 2], bmax_z[0, 2])]
        )
        corners_y = z_up_to_y_up(corners_z)
        sockets_y: Dict[str, List[float]] = {}
        for sname, spos in report.fir.sockets.items():
            sy = z_up_to_y_up(np.array([spos], dtype=np.float64))[0]
            sockets_y[sname] = [round(float(x), 9) for x in sy]

        manifest = {
            "schema": ASSET_MANIFEST_SCHEMA,
            "source_format": f"forma/{report.fir.source_version}",
            "asset_id": f"{report.fir.model_name}-{report.fir.graph_hash[:12]}",
            "model_name": report.fir.model_name,
            "source_frame": {"handedness": "right", "up": "Z", "length_unit": "m"},
            "delivery_frame": {"handedness": "right", "up": "Y", "length_unit": "m"},
            "model_uri": out_path.name,
            "nodes": manifest_nodes,
            "sockets_source_z_up_m": report.fir.sockets,
            "sockets_delivery_y_up_m": sockets_y,
            "bounds_delivery_m": {
                "min": [round(float(x), 9) for x in corners_y.min(axis=0)],
                "max": [round(float(x), 9) for x in corners_y.max(axis=0)],
            },
            "validation": {
                "representation": report.representation.lower(),
                "status": "validated" if (report.topology is None or report.topology.is_watertight) else "preview",
                "total_triangles": report.total_triangles,
                "volume_m3": report.volume_m3,
            },
            "source_hash": report.fir.source_sha256,
            "graph_hash": report.fir.graph_hash,
        }
        manifest_path = out_path.with_suffix(".asset.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return out_path, manifest_path


def validate_glb(glb_path: Path) -> Dict[str, Any]:
    """Validate a binary glTF 2.0 (.glb) against Khronos glTF 2.0 structural, accessor, skinning, and morph rules."""
    data = glb_path.read_bytes()
    errors: List[str] = []
    if len(data) < 20:
        raise GeometryError("E3080", "GLB file too small to contain header", operation="validate_glb")

    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        errors.append(f"Invalid GLB magic 0x{magic:08X}")
    if version != 2:
        errors.append(f"Unsupported glTF version {version}")
    if total_len != len(data):
        errors.append(f"GLB header length ({total_len}) != file size ({len(data)})")

    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A or json_len % 4 != 0:
        errors.append("Invalid or unaligned JSON chunk")
    json_end = 20 + json_len
    doc = json.loads(data[20:json_end].decode("utf-8"))

    bin_len, bin_type = struct.unpack_from("<II", data, json_end)
    if bin_type != 0x004E4942 or bin_len % 4 != 0:
        errors.append("Invalid or unaligned BIN chunk")
    bin_data = data[json_end + 8 : json_end + 8 + bin_len]

    buffers = doc.get("buffers", [])
    if not buffers or int(buffers[0].get("byteLength", -1)) > len(bin_data):
        errors.append("Buffer 0 byteLength missing or exceeds BIN chunk")

    bvs = doc.get("bufferViews", [])
    for bi, bv in enumerate(bvs):
        bo = int(bv.get("byteOffset", 0))
        bl = int(bv.get("byteLength", -1))
        if bo < 0 or bl < 0 or bo + bl > len(bin_data):
            errors.append(f"bufferView[{bi}] out of BIN bounds")

    # Node hierarchy: Khronos glTF 2.0 requires disjoint trees (no cycles, at most one parent per node)
    nodes = doc.get("nodes", [])
    parent_count = [0] * len(nodes)
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            if not isinstance(ch, int) or ch < 0 or ch >= len(nodes):
                errors.append(f"node[{ni}] has out-of-range child {ch}")
            else:
                parent_count[ch] += 1
                if parent_count[ch] > 1:
                    errors.append(f"node[{ch}] has multiple parents (violates glTF disjoint tree rule)")
    visited = [0] * len(nodes)  # 0=unvisited, 1=visiting, 2=done

    def _dfs(u: int) -> None:
        visited[u] = 1
        for ch in nodes[u].get("children", []):
            if isinstance(ch, int) and 0 <= ch < len(nodes):
                if visited[ch] == 1:
                    errors.append(f"Cycle detected in glTF node hierarchy at node[{ch}]")
                elif visited[ch] == 0:
                    _dfs(ch)
        visited[u] = 2

    for ni in range(len(nodes)):
        if visited[ni] == 0:
            _dfs(ni)

    accs = doc.get("accessors", [])
    skins = doc.get("skins", [])
    joint_counts_per_skin: List[int] = []
    for si, sk in enumerate(skins):
        jlist = sk.get("joints", [])
        if not jlist:
            errors.append(f"skin[{si}] has empty joints array")
        for jn in jlist:
            if not isinstance(jn, int) or jn < 0 or jn >= len(nodes):
                errors.append(f"skin[{si}] references invalid joint node {jn}")
        if "skeleton" in sk and (not isinstance(sk["skeleton"], int) or not (0 <= sk["skeleton"] < len(nodes))):
            errors.append(f"skin[{si}] has invalid skeleton root node")
        if "inverseBindMatrices" in sk:
            ibm_acc = accs[sk["inverseBindMatrices"]]
            ibm_bv = bvs[ibm_acc["bufferView"]]
            if "target" in ibm_bv:
                errors.append(f"skin[{si}] inverseBindMatrices bufferView must not define GPU target")
            if ibm_acc.get("type") != "MAT4" or ibm_acc.get("componentType") != 5126 or ibm_acc.get("count") != len(jlist):
                errors.append(f"skin[{si}] inverseBindMatrices accessor must be FLOAT MAT4 of count {len(jlist)}")
            else:
                raw_ibm = bin_data[ibm_bv.get("byteOffset", 0) : ibm_bv.get("byteOffset", 0) + ibm_bv["byteLength"]]
                mats = np.frombuffer(raw_ibm, dtype=np.float32).reshape(-1, 4, 4)
                if len(mats) != len(jlist) or not np.all(np.isfinite(mats)):
                    errors.append(f"skin[{si}] inverseBindMatrices contains non-finite values")
        joint_counts_per_skin.append(len(jlist))

    # Map mesh index -> skin index if bound on a node
    mesh_to_skin: Dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        if "skin" in nd:
            if "mesh" not in nd or not (0 <= int(nd["skin"]) < len(skins)):
                errors.append(f"node[{ni}] has skin without valid mesh or skin index")
            else:
                mesh_to_skin[int(nd["mesh"])] = int(nd["skin"])

    global_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    global_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    total_tris = 0
    has_uvs = False
    has_normals = False
    morph_target_count = 0

    for mi, m in enumerate(doc.get("meshes", [])):
        bound_joints = joint_counts_per_skin[mesh_to_skin[mi]] if mi in mesh_to_skin else None
        for pi, prim in enumerate(m.get("primitives", [])):
            attrs = prim["attributes"]
            pos_acc = accs[attrs["POSITION"]]
            pos_bv = bvs[pos_acc["bufferView"]]
            if pos_bv.get("byteOffset", 0) % 4 != 0:
                errors.append(f"mesh[{mi}].prim[{pi}] POSITION bufferView not 4-byte aligned")
            raw_pos = bin_data[pos_bv.get("byteOffset", 0) : pos_bv.get("byteOffset", 0) + pos_bv["byteLength"]]
            arr = np.frombuffer(raw_pos, dtype=np.float32).reshape(-1, 3)
            v_count = pos_acc["count"]
            if len(arr) != v_count or not np.all(np.isfinite(arr)):
                errors.append("Invalid POSITION accessor data")
            if "min" not in pos_acc or "max" not in pos_acc:
                errors.append("POSITION accessor missing required min/max")
            else:
                mn, mx = arr.min(axis=0), arr.max(axis=0)
                if not np.allclose(mn, pos_acc["min"], atol=1e-5) or not np.allclose(mx, pos_acc["max"], atol=1e-5):
                    errors.append("POSITION accessor min/max bounds mismatch")
                global_min = np.minimum(global_min, mn)
                global_max = np.maximum(global_max, mx)

            if "NORMAL" in attrs:
                has_normals = True
                n_acc = accs[attrs["NORMAL"]]
                n_bv = bvs[n_acc["bufferView"]]
                narr = np.frombuffer(bin_data[n_bv.get("byteOffset", 0) : n_bv.get("byteOffset", 0) + n_bv["byteLength"]], dtype=np.float32).reshape(-1, 3)
                if len(narr) != v_count or not np.all(np.isfinite(narr)):
                    errors.append("Invalid NORMAL accessor data")
                else:
                    nlen = np.linalg.norm(narr, axis=1)
                    if np.any(np.abs(nlen - 1.0) > 2e-2):
                        errors.append("NORMAL accessor contains non-unit vectors")

            if "TEXCOORD_0" in attrs:
                has_uvs = True
                uv_acc = accs[attrs["TEXCOORD_0"]]
                uv_bv = bvs[uv_acc["bufferView"]]
                uvarr = np.frombuffer(bin_data[uv_bv.get("byteOffset", 0) : uv_bv.get("byteOffset", 0) + uv_bv["byteLength"]], dtype=np.float32).reshape(-1, 2)
                if len(uvarr) != v_count or not np.all(np.isfinite(uvarr)):
                    errors.append("Invalid TEXCOORD_0 accessor data")

            if "JOINTS_0" in attrs or "WEIGHTS_0" in attrs:
                if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                    errors.append("Skinned primitive must define both JOINTS_0 and WEIGHTS_0")
                else:
                    j_acc = accs[attrs["JOINTS_0"]]
                    w_acc = accs[attrs["WEIGHTS_0"]]
                    j_bv = bvs[j_acc["bufferView"]]
                    w_bv = bvs[w_acc["bufferView"]]
                    j_dt = np.uint16 if j_acc.get("componentType") == 5123 else (np.uint8 if j_acc.get("componentType") == 5121 else None)
                    if j_dt is None or j_acc.get("type") != "VEC4" or j_acc.get("count") != v_count:
                        errors.append("JOINTS_0 accessor must be UNSIGNED_BYTE/UNSIGNED_SHORT VEC4 matching vertex count")
                    elif w_acc.get("componentType") != 5126 or w_acc.get("type") != "VEC4" or w_acc.get("count") != v_count:
                        errors.append("WEIGHTS_0 accessor must be FLOAT VEC4 matching vertex count")
                    else:
                        jarr = np.frombuffer(bin_data[j_bv.get("byteOffset", 0) : j_bv.get("byteOffset", 0) + j_bv["byteLength"]], dtype=j_dt).reshape(-1, 4)
                        warr = np.frombuffer(bin_data[w_bv.get("byteOffset", 0) : w_bv.get("byteOffset", 0) + w_bv["byteLength"]], dtype=np.float32).reshape(-1, 4)
                        if not np.all(np.isfinite(warr)) or np.any(warr < -1e-6):
                            errors.append("WEIGHTS_0 contains negative or non-finite weights")
                        wsum = np.sum(warr, axis=1)
                        if np.any(np.abs(wsum - 1.0) > 2e-3):
                            errors.append("WEIGHTS_0 rows do not sum to 1.0 within glTF 2.0 tolerance")
                        if bound_joints is not None:
                            active_j = jarr[warr > 0.0]
                            if len(active_j) > 0 and int(active_j.max()) >= bound_joints:
                                errors.append("JOINTS_0 index out of range for bound skin")

            targets = prim.get("targets", [])
            if targets:
                morph_target_count += len(targets)
                if "weights" in m and len(m["weights"]) != len(targets):
                    errors.append(f"mesh[{mi}] morph weights length != targets length")
                for ti, tgt in enumerate(targets):
                    if "POSITION" in tgt:
                        t_acc = accs[tgt["POSITION"]]
                        t_bv = bvs[t_acc["bufferView"]]
                        tarr = np.frombuffer(bin_data[t_bv.get("byteOffset", 0) : t_bv.get("byteOffset", 0) + t_bv["byteLength"]], dtype=np.float32).reshape(-1, 3)
                        if t_acc.get("type") != "VEC3" or len(tarr) != v_count or not np.all(np.isfinite(tarr)):
                            errors.append(f"mesh[{mi}] morph target[{ti}] POSITION invalid")
                        if "min" not in t_acc or "max" not in t_acc:
                            errors.append(f"mesh[{mi}] morph target[{ti}] POSITION missing required min/max")

            idx_acc = accs[prim["indices"]]
            idx_bv = bvs[idx_acc["bufferView"]]
            iarr = np.frombuffer(bin_data[idx_bv.get("byteOffset", 0) : idx_bv.get("byteOffset", 0) + idx_bv["byteLength"]], dtype=np.uint32)
            if len(iarr) != idx_acc["count"] or len(iarr) % 3 != 0 or (len(iarr) > 0 and int(iarr.max()) >= v_count):
                errors.append("Invalid index accessor")
            total_tris += len(iarr) // 3

    asset_extras = doc.get("asset", {}).get("extras", {})
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "file_bytes": len(data),
        "node_count": len(nodes),
        "mesh_count": len(doc.get("meshes", [])),
        "material_count": len(doc.get("materials", [])),
        "skin_count": len(skins),
        "joint_count": sum(joint_counts_per_skin),
        "morph_target_count": morph_target_count,
        "total_triangles": total_tris,
        "has_uvs": has_uvs,
        "has_normals": has_normals,
        "kine_contract": asset_extras.get("kine_contract"),
        "delivery_bounds_y_up_m": {
            "min": [round(float(x), 6) for x in global_min],
            "max": [round(float(x), 6) for x in global_max],
        },
    }


def export_obj(report: EvaluationReport, out_path: Path) -> Tuple[Path, Path]:
    meshes = collect_meshes(report.output)
    lines = ["# FormaLang v0.2 OBJ export (canonical Z-up, units: metres)"]
    v_offset = 1
    for idx, m in enumerate(meshes):
        lines.append(f"o {m.name or f'part_{idx}'}")
        for v in m.vertices:
            lines.append(f"v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}")
        for t in m.indices:
            lines.append(f"f {int(t[0]) + v_offset} {int(t[1]) + v_offset} {int(t[2]) + v_offset}")
        v_offset += len(m.vertices)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = out_path.with_suffix(".units.json")
    sidecar.write_text(
        json.dumps({"format": "obj", "units": "m", "coordinate_frame": {"handedness": "right", "up": "Z"}, "source_hash": report.fir.source_sha256}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path, sidecar


def export_stl(report: EvaluationReport, out_path: Path) -> Tuple[Path, Path]:
    meshes = collect_meshes(report.output)
    tris_total = sum(len(m.indices) for m in meshes)
    header = b"FormaLang v0.2 Binary STL (units: metres, Z-up)".ljust(80, b"\x00")[:80]
    parts = [header, struct.pack("<I", tris_total)]
    for m in meshes:
        for t in m.indices:
            v0, v1, v2 = m.vertices[t[0]], m.vertices[t[1]], m.vertices[t[2]]
            n = np.cross(v1 - v0, v2 - v0)
            nl = np.linalg.norm(n)
            if nl > 1e-15:
                n = n / nl
            parts.append(
                struct.pack(
                    "<12fH",
                    float(n[0]), float(n[1]), float(n[2]),
                    float(v0[0]), float(v0[1]), float(v0[2]),
                    float(v1[0]), float(v1[1]), float(v1[2]),
                    float(v2[0]), float(v2[1]), float(v2[2]),
                    0,
                )
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join(parts))
    sidecar = out_path.with_suffix(".units.json")
    sidecar.write_text(
        json.dumps({"format": "stl", "units": "m", "coordinate_frame": {"handedness": "right", "up": "Z"}, "source_hash": report.fir.source_sha256}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path, sidecar


# --- Section 10 Portable .formapack Packager & Security Validator ---

def pack_formapack(source_path: Path, report: EvaluationReport, out_pack: Path) -> Path:
    """Bundle source, FIR, validated GLB, and asset manifest into a content-addressed .formapack ZIP."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        glb_p, man_p = export_glb(report, tmp / f"{report.fir.model_name}.glb")
        fir_bytes = (report.fir.to_json(indent=2) + "\n").encode("utf-8")
        src_bytes = source_path.read_bytes()
        glb_bytes = glb_p.read_bytes()
        man_bytes = man_p.read_bytes() if man_p else b"{}"

        entries = {
            f"src/{source_path.name}": src_bytes,
            f"build/{report.fir.model_name}.fir": fir_bytes,
            f"build/{report.fir.model_name}.glb": glb_bytes,
            f"build/{report.fir.model_name}.asset.json": man_bytes,
        }
        checksums = {name: hashlib.sha256(blob).hexdigest() for name, blob in entries.items()}
        pack_manifest = {
            "schema": FORMAPACK_SCHEMA,
            "engine_version": "0.2.0",
            "entry_source": f"src/{source_path.name}",
            "model_name": report.fir.model_name,
            "coordinate_frame": report.fir.coordinate_frame,
            "graph_hash": report.fir.graph_hash,
            "files": {name: {"sha256": checksums[name], "bytes": len(entries[name])} for name in sorted(entries.keys())},
        }
        out_pack.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_pack, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(pack_manifest, indent=2) + "\n")
            for name, blob in sorted(entries.items()):
                zf.writestr(name, blob)
    return out_pack


def verify_formapack(pack_path: Path) -> Dict[str, Any]:
    """Verify .formapack security (no traversal, symlinks, duplicates, or zip bombs) and SHA-256 digests."""
    if not pack_path.is_file():
        raise SecurityIOError("E5020", f"Package not found: {pack_path}")

    with zipfile.ZipFile(pack_path, "r") as zf:
        infos = zf.infolist()
        seen = set()
        total_uncompressed = 0
        for info in infos:
            name = info.filename
            if name in seen:
                raise SecurityIOError("E5021", f"Duplicate archive entry rejected: {name}")
            seen.add(name)
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
                raise SecurityIOError("E5022", f"Path traversal rejected in .formapack: {name}")
            # Reject Unix symlinks (mode 0o120000 in external_attr upper 16 bits)
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise SecurityIOError("E5023", f"Symlink entry rejected in .formapack: {name}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_PACK_UNCOMPRESSED_BYTES:
                raise SecurityIOError("E5024", "Archive exceeds maximum uncompressed size limit (zip bomb guard)")

        if "manifest.json" not in seen:
            raise SecurityIOError("E5025", "Missing manifest.json in .formapack")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("schema") != FORMAPACK_SCHEMA:
            raise SecurityIOError("E5026", f"Unsupported .formapack schema '{manifest.get('schema')}'")

        for fname, meta in manifest.get("files", {}).items():
            if fname not in seen:
                raise SecurityIOError("E5027", f"Manifest file missing from archive: {fname}")
            blob = zf.read(fname)
            actual = hashlib.sha256(blob).hexdigest()
            if actual != meta["sha256"]:
                raise SecurityIOError("E5028", f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual}")

    return {
        "valid": True,
        "schema": manifest["schema"],
        "model_name": manifest["model_name"],
        "file_count": len(manifest["files"]),
        "total_uncompressed_bytes": total_uncompressed,
    }


def _step_float(v: float) -> str:
    if abs(v) < 1e-12:
        v = 0.0
    return f"{v:.6f}"


def _step_escape(text: str) -> str:
    return str(text).replace("'", "''").replace("\r", " ").replace("\n", " ")


def export_step(report: EvaluationReport, out_path: Path, prefer_occt: bool = False) -> Path:
    """Export evaluated solids as a faceted ISO-10303-21 STEP AP214 MANIFOLD_SOLID_BREP file (units: mm).

    When prefer_occt=True and Open CASCADE (OCP) is installed and supports all nodes in the FIR DAG,
    delegates to occt_export_analytic_step for true analytic B-Rep output.
    """
    if prefer_occt:
        from .brep_adapter import occt_export_analytic_step

        occt_path = occt_export_analytic_step(report, out_path)
        if occt_path is not None:
            return occt_path

    meshes = collect_meshes(report.output)
    if not meshes:
        raise GeometryError("E3191", "Cannot export STEP: model has no geometry", operation="export_step")

    model_esc = _step_escape(report.fir.model_name)
    file_esc = _step_escape(out_path.name)

    lines: List[str] = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('FormaLang v1.3.0 AP214 Faceted Mesh Export: {model_esc}'),'2;1');",
        f"FILE_NAME('{file_esc}','2027-01-01T00:00:00',('FormaLang'),('Omega Geometry'),'FormaLang 1.3.0','FormaLang','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]

    eid = 0

    def emit(body: str) -> int:
        nonlocal eid
        eid += 1
        lines.append(f"#{eid}={body};")
        return eid

    # Application & product context
    app_ctx = emit("APPLICATION_CONTEXT('automotive design')")
    emit(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})")
    prod_ctx = emit(f"PRODUCT_CONTEXT('',# {app_ctx},'mechanical')".replace("# ", "#"))
    prod = emit(f"PRODUCT('{model_esc}','{model_esc}','FormaLang Faceted Solid',(#{prod_ctx}))")
    pdf = emit(f"PRODUCT_DEFINITION_FORMATION('1','',#{prod})")
    pdc = emit(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
    pd = emit(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
    pds = emit(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")

    # Units (SI millimetres, radians, steradians)
    u_len = emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    u_ang = emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    u_sol = emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))")
    unc = emit(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#{u_len},'distance_accuracy_value','confusion accuracy')")
    geom_ctx = emit(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sol}))"
        f"REPRESENTATION_CONTEXT('Context3D','3D Context with UNIT and UNCERTAINTY'))"
    )

    origin = emit("CARTESIAN_POINT('',(0.,0.,0.))")
    axis_z = emit("DIRECTION('',(0.,0.,1.))")
    axis_x = emit("DIRECTION('',(1.,0.,0.))")
    world_axis = emit(f"AXIS2_PLACEMENT_3D('',#{origin},#{axis_z},#{axis_x})")

    brep_ids: List[int] = []
    for m_idx, mesh in enumerate(meshes):
        verts_mm = mesh.vertices.astype(np.float64) * 1000.0
        faces = mesh.indices.astype(np.int64)

        # Emit CARTESIAN_POINT & VERTEX_POINT for every vertex
        cp_ids: List[int] = []
        vp_ids: List[int] = []
        for vx, vy, vz in verts_mm:
            cp = emit(f"CARTESIAN_POINT('',({_step_float(float(vx))},{_step_float(float(vy))},{_step_float(float(vz))}))")
            vp = emit(f"VERTEX_POINT('',#{cp})")
            cp_ids.append(cp)
            vp_ids.append(vp)

        # Emit shared EDGE_CURVE per undirected edge (u < v)
        edge_map: Dict[Tuple[int, int], int] = {}

        def get_oriented_edge(u: int, v: int) -> int:
            if u < v:
                key = (u, v)
                same_sense = ".T."
            else:
                key = (v, u)
                same_sense = ".F."
            if key not in edge_map:
                a, b = key
                dv = verts_mm[b] - verts_mm[a]
                dlen = float(np.linalg.norm(dv))
                if dlen <= 1e-12:
                    dvec = np.array([1.0, 0.0, 0.0])
                    dlen = 1.0
                else:
                    dvec = dv / dlen
                dir_id = emit(f"DIRECTION('',({_step_float(float(dvec[0]))},{_step_float(float(dvec[1]))},{_step_float(float(dvec[2]))}))")
                vec_id = emit(f"VECTOR('',#{dir_id},{_step_float(dlen)})")
                line_id = emit(f"LINE('',#{cp_ids[a]},#{vec_id})")
                ec_id = emit(f"EDGE_CURVE('',#{vp_ids[a]},#{vp_ids[b]},#{line_id},.T.)")
                edge_map[key] = ec_id
            return emit(f"ORIENTED_EDGE('',*,*,#{edge_map[key]},{same_sense})")

        face_ids: List[int] = []
        for f_idx in range(len(faces)):
            i0, i1, i2 = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
            p0, p1, p2 = verts_mm[i0], verts_mm[i1], verts_mm[i2]
            e1 = p1 - p0
            e2 = p2 - p0
            nrm = np.cross(e1, e2)
            nlen = float(np.linalg.norm(nrm))
            if nlen <= 1e-12:
                continue
            nrm /= nlen
            e1_len = float(np.linalg.norm(e1))
            ref_x = e1 / e1_len if e1_len > 1e-12 else np.array([1.0, 0.0, 0.0])

            n_dir = emit(f"DIRECTION('',({_step_float(float(nrm[0]))},{_step_float(float(nrm[1]))},{_step_float(float(nrm[2]))}))")
            x_dir = emit(f"DIRECTION('',({_step_float(float(ref_x[0]))},{_step_float(float(ref_x[1]))},{_step_float(float(ref_x[2]))}))")
            ax3d = emit(f"AXIS2_PLACEMENT_3D('',#{cp_ids[i0]},#{n_dir},#{x_dir})")
            plane = emit(f"PLANE('',#{ax3d})")

            oe0 = get_oriented_edge(i0, i1)
            oe1 = get_oriented_edge(i1, i2)
            oe2 = get_oriented_edge(i2, i0)
            eloop = emit(f"EDGE_LOOP('',(#{oe0},#{oe1},#{oe2}))")
            fob = emit(f"FACE_OUTER_BOUND('',#{eloop},.T.)")
            af = emit(f"ADVANCED_FACE('',(#{fob}),#{plane},.T.)")
            face_ids.append(af)

        shell_name = (mesh.name or f"solid_{m_idx}").replace("'", "")
        face_refs = ",".join(f"#{fid}" for fid in face_ids)
        cshell = emit(f"CLOSED_SHELL('{shell_name}',({face_refs}))")
        brep = emit(f"MANIFOLD_SOLID_BREP('{shell_name}',#{cshell})")
        brep_ids.append(brep)

    item_refs = ",".join([f"#{world_axis}"] + [f"#{b}" for b in brep_ids])
    abrep = emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{report.fir.model_name}',({item_refs}),#{geom_ctx})")
    emit(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{abrep})")

    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _split_step_statements(data_block: str) -> List[str]:
    """Split an ISO-10303-21 DATA section into ';'-terminated statements, respecting '...' strings and /*...*/ comments."""
    out: List[str] = []
    buf: List[str] = []
    in_str = False
    i = 0
    n = len(data_block)
    while i < n:
        ch = data_block[i]
        if not in_str and ch == "/" and i + 1 < n and data_block[i + 1] == "*":
            end = data_block.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == "'":
            if in_str and i + 1 < n and data_block[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_str = not in_str
            buf.append(ch)
            i += 1
            continue
        if not in_str and ch == ";":
            stmt = " ".join("".join(buf).split())
            if stmt:
                out.append(stmt)
            buf = []
            i += 1
            continue
        buf.append(" " if ch in "\r\n\t" and not in_str else ch)
        i += 1
    tail = " ".join("".join(buf).split())
    if tail:
        out.append(tail)
    return out


def validate_step(step_path: Path) -> Dict[str, Any]:
    """Independently validate an ISO-10303-21 STEP AP214 file (both faceted and multi-line Open CASCADE analytic B-Rep)."""
    import re

    text = step_path.read_text(encoding="utf-8")
    errors: List[str] = []
    if not text.lstrip().startswith("ISO-10303-21;"):
        errors.append("Missing ISO-10303-21; header")
    if "HEADER;" not in text or "DATA;" not in text or not text.strip().endswith("END-ISO-10303-21;"):
        errors.append("Missing HEADER/DATA/END-ISO-10303-21 section markers")

    defined_ids: set[int] = set()
    referenced_ids: set[int] = set()
    counts: Dict[str, int] = {
        "MANIFOLD_SOLID_BREP": 0,
        "CLOSED_SHELL": 0,
        "ADVANCED_FACE": 0,
        "EDGE_CURVE": 0,
        "VERTEX_POINT": 0,
        "CYLINDRICAL_SURFACE": 0,
        "SPHERICAL_SURFACE": 0,
        "CONICAL_SURFACE": 0,
        "TOROIDAL_SURFACE": 0,
        "B_SPLINE_SURFACE": 0,
    }

    data_match = re.search(r"\bDATA\s*;(.*?)\bENDSEC\s*;", text, re.S)
    stmts = _split_step_statements(data_match.group(1)) if data_match else []

    for s in stmts:
        m = re.match(r"^#(\d+)\s*=\s*(.+)$", s)
        if not m:
            errors.append(f"Malformed STEP entity statement: {s[:60]}")
            continue
        eid = int(m.group(1))
        body = m.group(2).strip()
        if eid in defined_ids:
            errors.append(f"Duplicate STEP entity id #{eid}")
        defined_ids.add(eid)
        for key in counts:
            if re.search(rf"\b{key}\s*\(", body):
                counts[key] += 1
        # Strip quoted strings before scanning #entity references so '#123' in names isn't misread
        unquoted = re.sub(r"'(?:''|[^'])*'", "''", body)
        for ref in re.findall(r"#(\d+)", unquoted):
            referenced_ids.add(int(ref))

    dangling = sorted(referenced_ids - defined_ids)
    if dangling:
        errors.append(f"Dangling STEP references: {dangling[:5]}")
    if counts["MANIFOLD_SOLID_BREP"] < 1:
        errors.append("No MANIFOLD_SOLID_BREP entities found")
    if counts["ADVANCED_FACE"] < 1:
        errors.append("No ADVANCED_FACE entities found")

    analytic_surfaces = (
        counts["CYLINDRICAL_SURFACE"]
        + counts["SPHERICAL_SURFACE"]
        + counts["CONICAL_SURFACE"]
        + counts["TOROIDAL_SURFACE"]
        + counts["B_SPLINE_SURFACE"]
    )
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "file_bytes": step_path.stat().st_size,
        "entity_count": len(defined_ids),
        "solid_count": counts["MANIFOLD_SOLID_BREP"],
        "shell_count": counts["CLOSED_SHELL"],
        "face_count": counts["ADVANCED_FACE"],
        "edge_count": counts["EDGE_CURVE"],
        "vertex_count": counts["VERTEX_POINT"],
        "analytic_surface_count": analytic_surfaces,
        "is_analytic_brep": analytic_surfaces > 0 or "Open CASCADE" in text,
    }

"""Incremental DAG geometry evaluator v0.2 with semantic-hash caching and budget enforcement."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .diagnostics import GeometryError, ResourceLimitError
from .fir import FIRDocument, FIRNode, stable_node_id
from .geometry import (
    GeometryBudget,
    GeometryGroup,
    GeometryValue,
    IndexedMesh,
    Profile2D,
    TopologyReport,
    bevel_solid,
    collect_meshes,
    compute_bounds,
    compute_volume,
    csg_boolean,
    ensure_valid_solid,
    extrude_profile,
    import_svg_profile,
    loft_profiles,
    make_box,
    make_cylinder,
    make_heightfield,
    make_polygon_profile,
    make_rounded_rect_profile,
    make_bezier_profile,
    fillet_profile,
    shell_solid,
    make_sphere,
    revolve_profile,
    simplify_mesh,
    subdivide_mesh,
    sweep_profile,
    taper_solid,
    twist_solid,
    transform_geometry,
    uv_unwrap_mesh,
    validate_mesh,
)


@dataclass
class EvaluationReport:
    fir: FIRDocument
    output: GeometryValue
    representation: str
    bounds_min: Tuple[float, float, float]
    bounds_max: Tuple[float, float, float]
    volume_m3: float
    total_vertices: int
    total_triangles: int
    node_count: int
    cache_hits: int
    cache_misses: int
    elapsed_ms: float
    topology: Optional[TopologyReport] = None
    part_reports: List[Dict[str, object]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, object]:
        size = [self.bounds_max[i] - self.bounds_min[i] for i in range(3)]
        return {
            "model_name": self.fir.model_name,
            "output_node": self.fir.output_node_name,
            "representation": self.representation,
            "graph_hash": self.fir.graph_hash,
            "source_sha256": self.fir.source_sha256,
            "coordinate_frame": self.fir.coordinate_frame,
            "sockets": self.fir.sockets,
            "bounds_min_m": list(self.bounds_min),
            "bounds_max_m": list(self.bounds_max),
            "dimensions_m": size,
            "dimensions_mm": [s * 1000.0 for s in size],
            "volume_m3": self.volume_m3,
            "volume_mm3": self.volume_m3 * 1e9,
            "total_vertices": self.total_vertices,
            "total_triangles": self.total_triangles,
            "node_count": self.node_count,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "topology": self.topology.to_dict() if self.topology else None,
            "parts": self.part_reports,
        }


def _apply_uv_recursive(geom: GeometryValue, scale_m: float) -> GeometryValue:
    if isinstance(geom, IndexedMesh):
        return uv_unwrap_mesh(geom, scale_m=scale_m)
    if isinstance(geom, GeometryGroup):
        return GeometryGroup(
            children=[_apply_uv_recursive(c, scale_m) for c in geom.children],
            name=geom.name,
            stable_id=geom.stable_id,
        )
    return geom


def _stamp_child(geom: GeometryValue, suffix: str, model_name: str, base_name: str) -> GeometryValue:
    if isinstance(geom, IndexedMesh):
        m = geom.copy()
        m.name = f"{base_name}_{suffix}"
        m.stable_id = stable_node_id(model_name, m.name)
        return m
    if isinstance(geom, GeometryGroup):
        return GeometryGroup(
            children=[_stamp_child(c, f"{suffix}_{i}", model_name, base_name) for i, c in enumerate(geom.children)],
            name=f"{base_name}_{suffix}",
            stable_id=stable_node_id(model_name, f"{base_name}_{suffix}"),
        )
    return geom


class GeometryEvaluator:
    def __init__(self, budget: Optional[GeometryBudget] = None):
        self.budget = budget or GeometryBudget()
        self._cache: Dict[str, GeometryValue] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def evaluate(self, fir: FIRDocument) -> EvaluationReport:
        t0 = time.perf_counter()
        if len(fir.nodes) > self.budget.max_nodes:
            raise ResourceLimitError(
                "E6001", f"FIR graph node count ({len(fir.nodes)}) exceeds budget ({self.budget.max_nodes})"
            )

        values: Dict[str, GeometryValue] = {}
        hits = 0
        misses = 0

        for node in fir.nodes:
            if self.budget.cancelled:
                raise ResourceLimitError("E6002", "Evaluation cancelled", operation=node.operation_kind)

            if node.semantic_hash in self._cache:
                val = self._cache[node.semantic_hash]
                hits += 1
            else:
                val = self._eval_node(node, values, fir.model_name)
                self._cache[node.semantic_hash] = val
                misses += 1

            if isinstance(val, IndexedMesh):
                val = val.copy()
                val.name = node.name
                val.stable_id = node.stable_id
                if "default" in node.slot_bindings:
                    val = val.with_slot(node.slot_bindings["default"])
                    val.name = node.name
                    val.stable_id = node.stable_id
            elif isinstance(val, GeometryGroup):
                val = GeometryGroup(children=val.children, name=node.name, stable_id=node.stable_id)
            values[node.stable_id] = val

        output = values[fir.output_node_id]
        if isinstance(output, IndexedMesh) and output.representation == "EmptySolid":
            raise GeometryError(
                "E3060",
                f"Output shape '{fir.output_node_name}' evaluated to an EmptySolid",
                object_id=fir.output_node_id,
                operation="output",
            )

        meshes = collect_meshes(output)
        total_verts = sum(len(m.vertices) for m in meshes)
        total_tris = sum(len(m.indices) for m in meshes)
        if total_tris > self.budget.max_triangles:
            raise ResourceLimitError("E6003", f"Total triangle count ({total_tris}) exceeds budget ({self.budget.max_triangles})")
        if total_verts > self.budget.max_vertices:
            raise ResourceLimitError("E6004", f"Total vertex count ({total_verts}) exceeds budget ({self.budget.max_vertices})")

        bmin, bmax = compute_bounds(output)
        vol = compute_volume(output)
        topo: Optional[TopologyReport] = None
        part_reports: List[Dict[str, object]] = []

        if isinstance(output, IndexedMesh):
            topo = validate_mesh(output)
            rep_str = output.representation
            part_reports.append(
                {
                    "name": output.name,
                    "stable_id": output.stable_id,
                    "material_slot": output.slot_names[0] if output.slot_names else "default",
                    "triangles": len(output.indices),
                    "has_uvs": output.corner_uvs is not None,
                    "lod_error_m": output.lod_error_m,
                    "topology": topo.to_dict(),
                }
            )
        elif isinstance(output, GeometryGroup):
            rep_str = "Group"
            for m in meshes:
                mr = validate_mesh(m)
                part_reports.append(
                    {
                        "name": m.name,
                        "stable_id": m.stable_id,
                        "material_slot": m.slot_names[0] if m.slot_names else "default",
                        "triangles": len(m.indices),
                        "has_uvs": m.corner_uvs is not None,
                        "topology": mr.to_dict(),
                    }
                )
        else:
            rep_str = type(output).__name__

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EvaluationReport(
            fir=fir,
            output=output,
            representation=rep_str,
            bounds_min=bmin,
            bounds_max=bmax,
            volume_m3=vol,
            total_vertices=total_verts,
            total_triangles=total_tris,
            node_count=len(fir.nodes),
            cache_hits=hits,
            cache_misses=misses,
            elapsed_ms=elapsed_ms,
            topology=topo,
            part_reports=part_reports,
        )

    def _eval_node(self, node: FIRNode, values: Dict[str, GeometryValue], model_name: str) -> GeometryValue:
        op = node.operation_kind
        p = node.typed_parameters
        slot = node.slot_bindings.get("default", "default")

        if op == "box":
            return make_box(float(p["x"]), float(p["y"]), float(p["z"]), slot=slot)
        if op == "cylinder":
            return make_cylinder(float(p["r"]), float(p["h"]), int(p["segments"]), slot=slot)
        if op == "sphere":
            return make_sphere(float(p["r"]), int(p["segments"]), int(p["rings"]), slot=slot)
        if op == "polygon":
            return make_polygon_profile(p["points"])
        if op == "rounded_rect":
            return make_rounded_rect_profile(float(p["w"]), float(p["d"]), float(p["radius"]), int(p["segments"]))
        if op == "bezier_profile":
            return make_bezier_profile(p["points"], int(p["segments"]))
        if op == "fillet_profile":
            prof = values[node.operand_ids[0]]
            if not isinstance(prof, Profile2D):
                raise GeometryError("E3185", "fillet_profile operand is not a Profile2D", operation=op)
            return fillet_profile(prof, float(p["radius"]), int(p["segments"]))
        if op == "shell":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3188", "shell requires MeshSolid operand", operation=op)
            return shell_solid(child, float(p["thickness"]))
        if op == "svg_profile":
            return import_svg_profile(Path(p["path"]), scale_m_per_unit=float(p["scale_m"]))
        if op == "extrude":
            prof = values[node.operand_ids[0]]
            if not isinstance(prof, Profile2D):
                raise GeometryError("E3037", "extrude operand is not a Profile2D", operation=op)
            return extrude_profile(prof, float(p["h"]), slot=slot)
        if op == "revolve":
            prof = values[node.operand_ids[0]]
            if not isinstance(prof, Profile2D):
                raise GeometryError("E3103", "revolve operand is not a Profile2D", operation=op)
            return revolve_profile(prof, float(p["angle_rad"]), int(p["segments"]), slot=slot)
        if op == "sweep":
            prof = values[node.operand_ids[0]]
            if not isinstance(prof, Profile2D):
                raise GeometryError("E3112", "sweep operand is not a Profile2D", operation=op)
            return sweep_profile(prof, p["path"], slot=slot)
        if op == "loft":
            profs = [values[oid] for oid in node.operand_ids]
            if not all(isinstance(pr, Profile2D) for pr in profs):
                raise GeometryError("E3122", "loft operands must all be Profile2D", operation=op)
            return loft_profiles(profs, [float(h) for h in p["heights"]], slot=slot)  # type: ignore[arg-type]
        if op == "subdivide":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3172", "subdivide requires MeshSolid operand", operation=op)
            return subdivide_mesh(child, int(p["levels"]), budget=self.budget)
        if op == "twist":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3173", "twist requires MeshSolid operand", operation=op)
            return twist_solid(child, float(p["angle_rad"]))
        if op == "taper":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3174", "taper requires MeshSolid operand", operation=op)
            return taper_solid(child, float(p["top_scale"]))
        if op == "bevel":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3133", "bevel requires MeshSolid operand", operation=op)
            return bevel_solid(child, float(p["width"]), slot=slot)
        if op == "uv_unwrap":
            return _apply_uv_recursive(values[node.operand_ids[0]], float(p["scale_m"]))
        if op == "simplify":
            child = values[node.operand_ids[0]]
            if not isinstance(child, IndexedMesh):
                raise GeometryError("E3141", "simplify requires MeshSolid or Mesh operand", operation=op)
            return simplify_mesh(child, float(p["target_ratio"]))
        if op == "grain_uv":
            from .uv_lod import unwrap_grain_aligned_box_uvs

            tile_m = float(p["tile_size_m"])

            def _apply_grain(g: GeometryValue) -> GeometryValue:
                if isinstance(g, IndexedMesh):
                    return unwrap_grain_aligned_box_uvs(g, grain_axis="auto", tile_size_m=tile_m)
                if isinstance(g, GeometryGroup):
                    return GeometryGroup(children=[_apply_grain(c) for c in g.children], name=g.name)
                return g

            return _apply_grain(values[node.operand_ids[0]])
        if op == "airfoil_wing":
            from .surface import make_swept_wing

            return make_swept_wing(
                span=float(p["span"]),
                root_chord=float(p["root_chord"]),
                tip_chord=float(p["tip_chord"]),
                sweep_back=float(p["sweep_back"]),
                dihedral=float(p["dihedral"]),
                slot=slot,
                name=node.name,
            )
        if op == "feather_blade":
            from .surface import make_feather_blade

            return make_feather_blade(
                length=float(p["length"]),
                width=float(p["width"]),
                thickness=float(p["thickness"]),
                camber=float(p["camber"]),
                slot=slot,
                name=node.name,
            )
        if op == "fusiform":
            from .surface import make_fusiform_loft

            return make_fusiform_loft(
                length=float(p["length"]),
                max_width=float(p["max_width"]),
                max_height=float(p["max_height"]),
                stations=int(p["stations"]),
                slot=slot,
                name=node.name,
            )
        if op == "fin_blade":
            from .surface import make_fin_blade

            return make_fin_blade(
                base_length=float(p["base_length"]),
                height=float(p["height"]),
                thickness=float(p["thickness"]),
                sweep=float(p["sweep"]),
                slot=slot,
                name=node.name,
            )
        if op in ("human_figure", "quadruped_figure", "bird_figure", "fish_figure", "armchair", "sports_coupe"):
            from . import domains as _dom

            if op == "human_figure":
                asset = _dom.build_human_figure(
                    float(p["height"]), float(p.get("build", 1.0)), min(int(p.get("resolution", 24)), 64)
                )
            elif op == "quadruped_figure":
                asset = _dom.build_quadruped_animal(
                    float(p["body_length"]), float(p["hip_height"]), min(int(p.get("resolution", 24)), 64)
                )
            elif op == "bird_figure":
                asset = _dom.build_bird(float(p["body_length"]), float(p["wing_span"]), min(int(p.get("feather_count", 8)), 24))
            elif op == "fish_figure":
                asset = _dom.build_fish(float(p["length"]), float(p["body_height"]))
            elif op == "armchair":
                grp = _dom.build_designer_armchair(float(p["width"]), float(p["depth"]), float(p["height"]))
                return GeometryGroup(children=list(grp.children), name=node.name, stable_id=node.stable_id)
            else:
                grp = _dom.build_sports_coupe(float(p["length"]), float(p["width"]), float(p["height"]))
                return GeometryGroup(children=list(grp.children), name=node.name, stable_id=node.stable_id)
            mesh = asset.mesh
            mesh.name = node.name
            mesh.stable_id = node.stable_id
            if mesh.representation == "MeshSolid":
                mesh.representation = "Mesh"  # matches the static FIR kind (smooth-blended/instanced parts may overlap)
            return mesh
        if op == "heightfield":
            return make_heightfield(
                float(p["width"]), float(p["depth"]), float(p["max_height"]), int(p["rows"]), int(p["cols"]), int(p["seed"]), slot=slot
            )
        if op in ("move", "rotate", "scale", "mirror"):
            return transform_geometry(values[node.operand_ids[0]], op, p)
        if op == "linear_array":
            child = values[node.operand_ids[0]]
            count = int(p["count"])
            step = p["step"]
            items = []
            for i in range(count):
                delta = [step[0] * i, step[1] * i, step[2] * i]
                inst = transform_geometry(child, "move", {"delta": delta})
                items.append(_stamp_child(inst, str(i), model_name, node.name))
            return GeometryGroup(children=items, name=node.name, stable_id=node.stable_id)
        if op == "radial_array":
            child = values[node.operand_ids[0]]
            count = int(p["count"])
            axis = p["axis"]
            total_ang = float(p["total_angle_rad"])
            is_full = abs(total_ang - 2.0 * math.pi) < 1e-6
            denom = count if is_full else max(1, count - 1)
            items = []
            for i in range(count):
                ang = total_ang * i / denom
                inst = transform_geometry(child, "rotate", {"axis": axis, "angle_rad": ang})
                items.append(_stamp_child(inst, str(i), model_name, node.name))
            return GeometryGroup(children=items, name=node.name, stable_id=node.stable_id)
        if op == "group":
            return GeometryGroup(children=[values[oid] for oid in node.operand_ids], name=node.name, stable_id=node.stable_id)
        if op in ("union", "difference", "intersect"):
            a, b = values[node.operand_ids[0]], values[node.operand_ids[1]]
            if not isinstance(a, IndexedMesh) or not isinstance(b, IndexedMesh):
                raise GeometryError("E3053", f"{op}() requires MeshSolid operands", operation=op)
            res = csg_boolean(a, b, op, self.budget)
            if res.representation == "MeshSolid":
                ensure_valid_solid(res, op)
            return res

        raise GeometryError("E3099", f"Unsupported FIR operation '{op}'", operation=op)

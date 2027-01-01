"""ArchLang Shared Geometry SDK Adapter (Section 3, 9, 14): typed component instantiation with BIM contract."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .eval import EvaluationReport, GeometryEvaluator
from .sema import SemanticCompiler
from .types import TypedValue, make_quantity

ARCH_CONTRACT_SCHEMA = "omega.arch.component/0.3"


@dataclass
class ArchComponentResult:
    ifc_guid: str
    bim_class: str
    model_name: str
    dimensions_m: List[float]
    bounds_min_m: List[float]
    bounds_max_m: List[float]
    sockets_m: Dict[str, List[float]]
    volume_m3: float
    graph_hash: str
    source_sha256: str
    watertight_all_parts: bool
    report: EvaluationReport

    def to_contract_dict(self) -> Dict[str, Any]:
        return {
            "schema": ARCH_CONTRACT_SCHEMA,
            "ifc_guid": self.ifc_guid,
            "bim_class": self.bim_class,
            "model_name": self.model_name,
            "coordinate_frame": {"handedness": "right", "up": "Z", "length_unit": "m"},
            "dimensions_m": self.dimensions_m,
            "bounds_min_m": self.bounds_min_m,
            "bounds_max_m": self.bounds_max_m,
            "sockets_m": self.sockets_m,
            "volume_m3": self.volume_m3,
            "watertight_all_parts": self.watertight_all_parts,
            "graph_hash": self.graph_hash,
            "source_sha256": self.source_sha256,
        }


def instantiate_arch_component(
    source_path: Path,
    model_name: Optional[str] = None,
    length_params_mm: Optional[Dict[str, float]] = None,
    bim_class: str = "IfcFurniture",
    ifc_guid: Optional[str] = None,
) -> ArchComponentResult:
    """
    Instantiate a FormaLang parametric component for ArchLang without exposing parser internals.
    Preserves ArchLang ownership of BIM classification & IFC GUID while guaranteeing measured bounds and sockets.
    """
    src = source_path.read_text(encoding="utf-8")
    overrides: Dict[str, TypedValue] = {}
    for k, val_mm in (length_params_mm or {}).items():
        overrides[k] = make_quantity(float(val_mm), "mm")

    fir = SemanticCompiler().compile_source(
        src,
        filename=str(source_path),
        entry=model_name,
        project_root=source_path.parent,
        param_overrides=overrides,
    )
    rep = GeometryEvaluator().evaluate(fir)
    dims = [rep.bounds_max[i] - rep.bounds_min[i] for i in range(3)]
    wt_all = all(p["topology"]["is_watertight"] for p in rep.part_reports)
    guid = ifc_guid or str(uuid.uuid5(uuid.NAMESPACE_DNS, f"omega.arch::{fir.model_name}::{fir.graph_hash}"))

    return ArchComponentResult(
        ifc_guid=guid,
        bim_class=bim_class,
        model_name=fir.model_name,
        dimensions_m=dims,
        bounds_min_m=list(rep.bounds_min),
        bounds_max_m=list(rep.bounds_max),
        sockets_m=dict(fir.sockets),
        volume_m3=rep.volume_m3,
        graph_hash=fir.graph_hash,
        source_sha256=fir.source_sha256,
        watertight_all_parts=wt_all,
        report=rep,
    )

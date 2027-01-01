"""FormaIR (FIR) versioned immutable modelling graph, stable IDs, sockets, and structural hashing."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

FIR_SCHEMA_VERSION = "forma.ir/0.2"
FORMA_UUID_NAMESPACE = uuid.UUID("6f726d61-4c61-6e67-8000-000000000200")


def stable_node_id(model_name: str, node_name: str) -> str:
    """Deterministic UUIDv5 independent of transient runtime pointers."""
    return str(uuid.uuid5(FORMA_UUID_NAMESPACE, f"{model_name}::{node_name}"))


def canonical_json(obj: Any) -> str:
    """Canonical deterministic JSON encoding with normalized floats."""
    def _normalize(v: Any) -> Any:
        if isinstance(v, float):
            if abs(v) < 1e-15:
                return 0.0
            return round(v, 12)
        if isinstance(v, dict):
            return {k: _normalize(v[k]) for k in sorted(v.keys())}
        if isinstance(v, (list, tuple)):
            return [_normalize(x) for x in v]
        return v

    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_semantic_hash(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass
class FIRNode:
    name: str
    stable_id: str
    operation_kind: str
    operand_ids: List[str]
    typed_parameters: Dict[str, Any]
    representation: str  # MeshSolid | Mesh | Profile2D | Group | EmptySolid
    slot_bindings: Dict[str, str] = field(default_factory=dict)
    source_span: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    capability_requirements: List[str] = field(default_factory=lambda: ["cpu-mesh-v0.2"])
    semantic_hash: str = ""

    def finalize_hash(self, operand_hashes: Dict[str, str], backend_version: str = "omega-geometry/0.2") -> str:
        payload = {
            "schema_version": FIR_SCHEMA_VERSION,
            "operation_kind": self.operation_kind,
            "operand_hashes": [operand_hashes[oid] for oid in self.operand_ids],
            "typed_parameters": self.typed_parameters,
            "slot_bindings": self.slot_bindings,
            "representation": self.representation,
            "backend_version": backend_version,
        }
        self.semantic_hash = compute_semantic_hash(payload)
        return self.semantic_hash

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": FIR_SCHEMA_VERSION,
            "name": self.name,
            "stable_id": self.stable_id,
            "operation_kind": self.operation_kind,
            "operand_ids": self.operand_ids,
            "typed_parameters": self.typed_parameters,
            "representation": self.representation,
            "slot_bindings": self.slot_bindings,
            "source_span": self.source_span,
            "provenance": self.provenance,
            "capability_requirements": self.capability_requirements,
            "semantic_hash": self.semantic_hash,
        }


@dataclass
class FIRDocument:
    schema_version: str
    source_version: str
    model_name: str
    source_file: str
    source_sha256: str
    coordinate_frame: Dict[str, str]
    parameters: Dict[str, Dict[str, Any]]
    nodes: List[FIRNode]  # topologically sorted
    output_node_id: str
    output_node_name: str
    graph_hash: str
    sockets: Dict[str, List[float]] = field(default_factory=dict)

    def node_map(self) -> Dict[str, FIRNode]:
        return {n.stable_id: n for n in self.nodes}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_version": self.source_version,
            "model_name": self.model_name,
            "source_file": self.source_file,
            "source_sha256": self.source_sha256,
            "coordinate_frame": self.coordinate_frame,
            "parameters": self.parameters,
            "sockets": self.sockets,
            "output_node_id": self.output_node_id,
            "output_node_name": self.output_node_name,
            "graph_hash": self.graph_hash,
            "nodes": [n.to_dict() for n in self.nodes],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FIRDocument":
        nodes = [
            FIRNode(
                name=n["name"],
                stable_id=n["stable_id"],
                operation_kind=n["operation_kind"],
                operand_ids=list(n["operand_ids"]),
                typed_parameters=dict(n["typed_parameters"]),
                representation=n["representation"],
                slot_bindings=dict(n.get("slot_bindings", {})),
                source_span=n.get("source_span"),
                provenance=dict(n.get("provenance", {})),
                capability_requirements=list(n.get("capability_requirements", [])),
                semantic_hash=n.get("semantic_hash", ""),
            )
            for n in data["nodes"]
        ]
        return cls(
            schema_version=data["schema_version"],
            source_version=data["source_version"],
            model_name=data["model_name"],
            source_file=data["source_file"],
            source_sha256=data["source_sha256"],
            coordinate_frame=dict(data["coordinate_frame"]),
            parameters=dict(data["parameters"]),
            sockets=dict(data.get("sockets", {})),
            nodes=nodes,
            output_node_id=data["output_node_id"],
            output_node_name=data["output_node_name"],
            graph_hash=data["graph_hash"],
        )

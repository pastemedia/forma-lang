"""Transactional source-preserving patcher for .formapatch.json (schema forma.patch/0.1)."""

from __future__ import annotations

import difflib
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .diagnostics import ParseError, TypeAndSemaError
from .eval import EvaluationReport, GeometryEvaluator
from .sema import SemanticCompiler
from .syntax import ParamDecl, SlotDecl, parse_source

PATCH_SCHEMA = "forma.patch/0.1"


def source_revision_id(source: str) -> str:
    return "sha256:" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


@dataclass
class PatchPreview:
    base_revision: str
    new_revision: str
    patched_source: str
    unified_diff: str
    before_report: Optional[EvaluationReport]
    after_report: EvaluationReport
    operations_applied: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": PATCH_SCHEMA,
            "base_revision": self.base_revision,
            "new_revision": self.new_revision,
            "operations_applied": self.operations_applied,
            "unified_diff": self.unified_diff,
            "before_bounds_mm": (
                [
                    (self.before_report.bounds_max[i] - self.before_report.bounds_min[i]) * 1000.0
                    for i in range(3)
                ]
                if self.before_report
                else None
            ),
            "after_bounds_mm": [
                (self.after_report.bounds_max[i] - self.after_report.bounds_min[i]) * 1000.0
                for i in range(3)
            ],
            "cache_hits": self.after_report.cache_hits,
            "cache_misses": self.after_report.cache_misses,
        }


def _format_patch_value(val_spec: Any) -> str:
    if isinstance(val_spec, dict) and "number" in val_spec and "unit" in val_spec:
        num = val_spec["number"]
        if isinstance(num, bool) or not isinstance(num, (int, float)) or not math.isfinite(float(num)):
            raise ParseError("E1050", f"Patch numeric value must be finite: {num!r}")
        num_str = str(int(num)) if isinstance(num, float) and num.is_integer() else str(num)
        return f"{num_str}{val_spec['unit']}"
    if isinstance(val_spec, bool):
        return "true" if val_spec else "false"
    if isinstance(val_spec, (int, float)):
        if not math.isfinite(float(val_spec)):
            raise ParseError("E1050", f"Patch numeric value must be finite: {val_spec!r}")
        return str(val_spec)
    if isinstance(val_spec, str):
        return json.dumps(val_spec)
    raise ParseError("E1050", f"Unsupported patch value specification: {val_spec!r}")


def preview_patch(
    source: str,
    patch_doc: Dict[str, Any],
    filename: str = "<input>",
    entry: Optional[str] = None,
    evaluator: Optional[GeometryEvaluator] = None,
) -> PatchPreview:
    if patch_doc.get("schema") != PATCH_SCHEMA:
        raise ParseError(
            "E1051",
            f"Unsupported patch schema '{patch_doc.get('schema')}'; expected '{PATCH_SCHEMA}'",
        )

    current_rev = source_revision_id(source)
    expected_rev = patch_doc.get("base_revision")
    if expected_rev is not None and expected_rev != current_rev:
        # Also allow matching full sha256
        full_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if expected_rev != full_hash and expected_rev != f"sha256:{full_hash}":
            raise TypeAndSemaError(
                "E2100",
                f"Stale patch base_revision '{expected_rev}'; current source revision is '{current_rev}'",
                operation="patch",
                repair_hint="Re-read the current source revision before generating a patch.",
            )

    doc = parse_source(source, filename=filename)
    compiler = SemanticCompiler()
    ev = evaluator or GeometryEvaluator()

    # Compile & evaluate baseline first (primes incremental cache!)
    before_fir = compiler.compile_document(doc, source=source, filename=filename, entry=entry)
    before_rep = ev.evaluate(before_fir)

    ops = patch_doc.get("operations", [])
    if not isinstance(ops, list) or not ops:
        raise ParseError("E1052", "Patch 'operations' must be a non-empty list")

    # Collect surgical byte-range replacements (preserving comments and untouched formatting)
    replacements: List[Tuple[int, int, str]] = []
    model_map = {m.name: m for m in doc.models}

    for op_item in ops:
        kind = op_item.get("op")
        model_name = op_item.get("model") or before_fir.model_name
        if model_name not in model_map:
            raise TypeAndSemaError("E2101", f"Patch target model '{model_name}' not found", operation="patch")
        model = model_map[model_name]

        if kind == "set_parameter":
            pname = op_item.get("parameter")
            param_decl = next((s for s in model.stmts if isinstance(s, ParamDecl) and s.name == pname), None)
            if param_decl is None:
                raise TypeAndSemaError(
                    "E2102", f"Parameter '{pname}' not found in model '{model_name}'", operation="patch"
                )
            new_text = _format_patch_value(op_item["value"])
            replacements.append((param_decl.value_span.start_offset, param_decl.value_span.end_offset, new_text))
        elif kind == "set_slot":
            target = op_item.get("target")
            slot_decl = next((s for s in model.stmts if isinstance(s, SlotDecl) and s.target == target), None)
            if slot_decl is None:
                raise TypeAndSemaError(
                    "E2103", f"Slot declaration for '{target}' not found in model '{model_name}'", operation="patch"
                )
            new_text = json.dumps(str(op_item["slot"]))
            replacements.append((slot_decl.value_span.start_offset, slot_decl.value_span.end_offset, new_text))
        else:
            raise ParseError("E1053", f"Unsupported patch operation '{kind}' (supported: set_parameter, set_slot)")

    # Reject overlapping replacements before applying back-to-front
    replacements.sort(key=lambda r: (r[0], r[1]))
    for idx in range(1, len(replacements)):
        prev_start, prev_end, _ = replacements[idx - 1]
        cur_start, cur_end, _ = replacements[idx]
        if cur_start < prev_end:
            raise TypeAndSemaError(
                "E2104",
                f"Overlapping patch operations detected at offsets [{prev_start}:{prev_end}] and [{cur_start}:{cur_end}]",
                operation="patch",
                repair_hint="Provide at most one replacement per parameter or slot in a single patch.",
            )

    # Apply replacements from back to front so offsets stay valid
    replacements.sort(key=lambda r: r[0], reverse=True)
    patched = source
    for start, end, new_text in replacements:
        patched = patched[:start] + new_text + patched[end:]

    # Validate patched source fully (syntax + types + requires + geometry)
    after_fir = compiler.compile_source(patched, filename=filename, entry=entry)
    after_rep = ev.evaluate(after_fir)

    diff = "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"{filename} ({current_rev})",
            tofile=f"{filename} ({source_revision_id(patched)})",
        )
    )

    return PatchPreview(
        base_revision=current_rev,
        new_revision=source_revision_id(patched),
        patched_source=patched,
        unified_diff=diff,
        before_report=before_rep,
        after_report=after_rep,
        operations_applied=len(ops),
    )

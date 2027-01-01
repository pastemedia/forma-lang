"""FormaLang v1.0.0 AI-Native Agent SDK: closed-loop inspect, verified transactional patching,
deterministic parameter goal-seeking, and MCP/function-calling JSON tool schemas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bom import check_assembly_interference, generate_bom
from .diagnostics import FormaError
from .eval import EvaluationReport, GeometryEvaluator
from .patch import PatchPreview, preview_patch, source_revision_id
from .sema import SemanticCompiler


@dataclass
class VerifiedPatchResult:
    ok: bool
    base_revision: str
    new_revision: Optional[str]
    patched_source: Optional[str]
    unified_diff: str
    bom_totals: Optional[Dict[str, Any]]
    interference_status: Optional[str]
    error: Optional[Dict[str, Any]] = None
    repair_hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "base_revision": self.base_revision,
            "new_revision": self.new_revision,
            "unified_diff": self.unified_diff,
            "bom_totals": self.bom_totals,
            "interference_status": self.interference_status,
            "error": self.error,
            "repair_hint": self.repair_hint,
        }


class FormaAgentSDK:
    """High-level deterministic tool surface for AI agents authoring and verifying .forma models."""

    def __init__(self) -> None:
        self.compiler = SemanticCompiler()
        self.evaluator = GeometryEvaluator()

    def inspect_source(self, source: str, filename: str = "<input>", entry: Optional[str] = None) -> Dict[str, Any]:
        """Return a token-compact JSON summary of a .forma model for AI context windows."""
        fir = self.compiler.compile_source(source, filename=filename, entry=entry)
        rep = self.evaluator.evaluate(fir)
        bom = generate_bom(rep)
        inter = check_assembly_interference(rep)
        return {
            "schema": "forma.agent.inspect/1.0",
            "model_name": fir.model_name,
            "revision": source_revision_id(source),
            "parameters": fir.parameters,
            "sockets": fir.sockets,
            "dimensions_mm": [round((b - a) * 1000.0, 3) for a, b in zip(rep.bounds_min, rep.bounds_max)],
            "volume_cm3": bom["totals"]["volume_cm3"],
            "mass_g": bom["totals"]["mass_g"],
            "part_count": bom["part_count"],
            "all_watertight": bom["all_watertight"],
            "interference_status": inter["status"],
        }

    def apply_verified_patch(
        self,
        source: str,
        patch_doc: Dict[str, Any],
        filename: str = "<input>",
        entry: Optional[str] = None,
        require_no_interference: bool = True,
    ) -> VerifiedPatchResult:
        """Transactionally validate, compile, evaluate, and verify a patch; roll back on any failure."""
        base_rev = source_revision_id(source)
        try:
            prev: PatchPreview = preview_patch(source, patch_doc, filename=filename, entry=entry)
        except FormaError as exc:
            return VerifiedPatchResult(
                ok=False,
                base_revision=base_rev,
                new_revision=None,
                patched_source=None,
                unified_diff="",
                bom_totals=None,
                interference_status=None,
                error=exc.diagnostic.to_dict(),
                repair_hint=f"Patch rolled back due to {exc.diagnostic.code}: {exc.diagnostic.message}",
            )

        bom = generate_bom(prev.after_report)
        inter = check_assembly_interference(prev.after_report)
        if not bom["all_watertight"]:
            return VerifiedPatchResult(
                ok=False,
                base_revision=base_rev,
                new_revision=None,
                patched_source=None,
                unified_diff=prev.unified_diff,
                bom_totals=bom["totals"],
                interference_status=inter["status"],
                error={"code": "E3901", "message": "Patched geometry is not watertight"},
                repair_hint="Adjust parameter bounds so CSG/offset operations stay strictly within solid walls.",
            )
        if require_no_interference and inter["status"] != "PASS":
            return VerifiedPatchResult(
                ok=False,
                base_revision=base_rev,
                new_revision=None,
                patched_source=None,
                unified_diff=prev.unified_diff,
                bom_totals=bom["totals"],
                interference_status=inter["status"],
                error={"code": "E3902", "message": f"Assembly interference detected ({inter['interfering_count']} pairs)"},
                repair_hint="Use align_socket() or increase clearance between colliding parts.",
            )

        return VerifiedPatchResult(
            ok=True,
            base_revision=prev.base_revision,
            new_revision=prev.new_revision,
            patched_source=prev.patched_source,
            unified_diff=prev.unified_diff,
            bom_totals=bom["totals"],
            interference_status=inter["status"],
        )

    def _eval_metric(self, report: EvaluationReport, metric: str) -> float:
        bom = generate_bom(report)
        if metric == "mass_g":
            return float(bom["totals"]["mass_g"])
        if metric == "volume_cm3":
            return float(bom["totals"]["volume_cm3"])
        dims_mm = [(b - a) * 1000.0 for a, b in zip(report.bounds_min, report.bounds_max)]
        if metric == "dim_x_mm":
            return float(dims_mm[0])
        if metric == "dim_y_mm":
            return float(dims_mm[1])
        if metric == "dim_z_mm":
            return float(dims_mm[2])
        raise ValueError(f"Unsupported goal metric '{metric}'")

    def solve_parameter_goal(
        self,
        source: str,
        parameter: str,
        metric: str,
        target_value: float,
        min_val: float,
        max_val: float,
        unit: str = "mm",
        filename: str = "<input>",
        entry: Optional[str] = None,
        max_iters: int = 24,
        tol: float = 1e-2,
    ) -> Dict[str, Any]:
        """Deterministic 1D bisection solver returning a verified forma.patch/0.1 hitting target_value."""
        fir0 = self.compiler.compile_source(source, filename=filename, entry=entry)
        model_name = fir0.model_name
        base_rev = source_revision_id(source)

        def eval_at(val: float) -> Tuple[float, PatchPreview]:
            pdoc = {
                "schema": "forma.patch/0.1",
                "base_revision": base_rev,
                "operations": [
                    {
                        "op": "set_parameter",
                        "model": model_name,
                        "parameter": parameter,
                        "value": {"number": round(val, 4), "unit": unit},
                    }
                ],
            }
            prev = preview_patch(source, pdoc, filename=filename, entry=entry)
            return self._eval_metric(prev.after_report, metric), prev

        lo, hi = float(min_val), float(max_val)
        f_lo, prev_lo = eval_at(lo)
        f_hi, prev_hi = eval_at(hi)
        increasing = f_hi >= f_lo

        best_val = lo
        best_metric = f_lo
        best_prev = prev_lo
        if abs(f_hi - target_value) < abs(best_metric - target_value):
            best_val, best_metric, best_prev = hi, f_hi, prev_hi

        iters = 0
        for iters in range(1, max_iters + 1):
            mid = 0.5 * (lo + hi)
            f_mid, prev_mid = eval_at(mid)
            if abs(f_mid - target_value) < abs(best_metric - target_value):
                best_val, best_metric, best_prev = mid, f_mid, prev_mid
            if abs(f_mid - target_value) <= tol:
                break
            if (f_mid < target_value) == increasing:
                lo = mid
            else:
                hi = mid

        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": base_rev,
            "operations": [
                {
                    "op": "set_parameter",
                    "model": model_name,
                    "parameter": parameter,
                    "value": {"number": round(best_val, 4), "unit": unit},
                }
            ],
        }
        return {
            "schema": "forma.agent.solve/1.0",
            "converged": abs(best_metric - target_value) <= max(tol, abs(target_value) * 1e-3),
            "iterations": iters,
            "parameter": parameter,
            "solved_value": round(best_val, 4),
            "unit": unit,
            "metric": metric,
            "target_value": target_value,
            "achieved_value": round(best_metric, 4),
            "error": round(abs(best_metric - target_value), 4),
            "patch": patch_doc,
            "patched_source": best_prev.patched_source,
            "unified_diff": best_prev.unified_diff,
        }


def export_agent_tool_schemas() -> List[Dict[str, Any]]:
    """Return MCP / OpenAI / Gemini function-calling JSON schemas for FormaLang v1.0.0."""
    return [
        {
            "name": "forma_inspect",
            "description": "Compile and inspect a .forma model, returning revision hash, parameters, sockets, bounds, mass, and interference status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "Path to .forma file"},
                },
                "required": ["file"],
            },
        },
        {
            "name": "forma_patch",
            "description": "Apply a transactional forma.patch/0.1 parameter edit with SHA-256 base_revision lock and automatic rollback on constraint or collision failure.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "patch": {"type": "object", "description": "forma.patch/0.1 document"},
                    "require_no_interference": {"type": "boolean", "default": True},
                },
                "required": ["file", "patch"],
            },
        },
        {
            "name": "forma_solve_param",
            "description": "Deterministically solve a single .forma length parameter to hit a target mass (g), volume (cm3), or dimension (mm).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "parameter": {"type": "string"},
                    "metric": {"type": "string", "enum": ["mass_g", "volume_cm3", "dim_x_mm", "dim_y_mm", "dim_z_mm"]},
                    "target_value": {"type": "number"},
                    "min_val": {"type": "number"},
                    "max_val": {"type": "number"},
                    "unit": {"type": "string", "default": "mm"},
                },
                "required": ["file", "parameter", "metric", "target_value", "min_val", "max_val"],
            },
        },
        {
            "name": "forma_export",
            "description": "Export a verified .forma model to binary glTF 2.0 (.glb), ISO-10303-21 STEP AP214 (.step), OBJ, or STL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "format": {"type": "string", "enum": ["glb", "step", "obj", "stl"]},
                    "out": {"type": "string"},
                },
                "required": ["file", "format", "out"],
            },
        },
    ]

"""FormaLang AI-Authoring Token Economy & Validity Benchmark (Master Plan Section 8).

Measures approximate tokens (chars/4 proxy; no claim of vendor-specific tokenizer identity),
compile/eval latency, watertight validity, and single-parameter patch payload size across
core mechanical, furniture, and domain-builder fixtures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formalang.bom import generate_bom
from formalang.eval import GeometryEvaluator
from formalang.patch import source_revision_id
from formalang.sema import SemanticCompiler


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def run_ai_benchmark() -> Dict[str, Any]:
    compiler = SemanticCompiler()
    evaluator = GeometryEvaluator()
    fixtures = [
        ROOT / "examples" / "table.forma",
        ROOT / "examples" / "mounting_plate.forma",
        ROOT / "examples" / "modular_enclosure_assembly.forma",
        ROOT / "examples" / "furniture" / "dining_chair.forma",
        ROOT / "examples" / "gallery" / "quadcopter_frame.forma",
    ]
    rows: List[Dict[str, Any]] = []
    for fp in fixtures:
        src = fp.read_text(encoding="utf-8")
        t0 = time.perf_counter()
        fir = compiler.compile_source(src, filename=str(fp))
        rep = evaluator.evaluate(fir)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        bom = generate_bom(rep)
        rev = source_revision_id(src)
        first_param = next(iter(fir.parameters.keys()), None)
        patch_tokens = None
        if first_param:
            patch_json = json.dumps(
                {
                    "schema": "forma.patch/0.1",
                    "base_revision": rev,
                    "operations": [
                        {
                            "op": "set_parameter",
                            "model": fir.model_name,
                            "parameter": first_param,
                            "value": {"number": 100, "unit": "mm"},
                        }
                    ],
                },
                separators=(",", ":"),
            )
            patch_tokens = _approx_tokens(patch_json)
        rows.append(
            {
                "fixture": fp.name,
                "source_chars": len(src),
                "approx_source_tokens": _approx_tokens(src),
                "approx_patch_tokens": patch_tokens,
                "fir_nodes": len(fir.nodes),
                "triangles": int(rep.total_triangles),
                "all_watertight": bool(bom["all_watertight"]),
                "compile_eval_ms": round(dt_ms, 2),
            }
        )
    return {
        "schema": "forma.ai_benchmark/1.0",
        "tokenizer_note": "chars/4 proxy (not vendor tokenizer)",
        "fixtures_tested": len(rows),
        "all_valid": all(r["all_watertight"] for r in rows),
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_ai_benchmark(), indent=2))

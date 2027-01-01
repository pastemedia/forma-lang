"""Section 15 reproducible benchmark harness for FormaLang v0.1."""

from __future__ import annotations

import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from formalang import GeometryEvaluator, SemanticCompiler, export_glb, preview_patch, source_revision_id


def _bench(fn: Callable[[], None], runs: int = 15) -> Dict[str, float]:
    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[min(len(times) - 1, int(len(times) * 0.95))]
    return {"runs": runs, "p50_ms": round(p50, 3), "p95_ms": round(p95, 3), "min_ms": round(times[0], 3)}


def main() -> None:
    compiler = SemanticCompiler()
    table_src = (ROOT / "examples" / "table.forma").read_text(encoding="utf-8")
    plate_src = (ROOT / "examples" / "mounting_plate.forma").read_text(encoding="utf-8")

    # 1000-node synthetic parse/type-check stress test
    lines = ["@version 0.1;", "model stress1000 {"]
    lines.append("  shape n0 = box(10mm, 10mm, 10mm);")
    for i in range(1, 1000):
        lines.append(f"  shape n{i} = move(n{i-1}, (1mm, 0mm, 0mm));")
    lines.append("  output n999;")
    lines.append("}")
    stress_src = "\n".join(lines)

    results: Dict[str, object] = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
        },
        "benchmarks": {},
    }

    b = results["benchmarks"]
    assert isinstance(b, dict)

    b["parse_typecheck_1000_nodes"] = _bench(lambda: compiler.compile_source(stress_src), runs=5)
    b["compile_eval_table_cold"] = _bench(lambda: GeometryEvaluator().evaluate(compiler.compile_source(table_src)), runs=20)
    b["compile_eval_plate_csg_cold"] = _bench(lambda: GeometryEvaluator().evaluate(compiler.compile_source(plate_src)), runs=10)

    # Warm parameter edit benchmark
    rev = source_revision_id(table_src)
    patch_doc = {
        "schema": "forma.patch/0.1",
        "base_revision": rev,
        "operations": [{"op": "set_parameter", "model": "table", "parameter": "width", "value": {"number": 1400, "unit": "mm"}}],
    }
    warm_ev = GeometryEvaluator()
    warm_ev.evaluate(compiler.compile_source(table_src))
    b["param_edit_table_warm"] = _bench(lambda: preview_patch(table_src, patch_doc, evaluator=warm_ev), runs=20)

    # 100k-triangle sphere GLB export benchmark (250 segments x 202 rings ≈ 100,500 tris)
    sphere_100k_src = """@version 0.1;
model s100k {
  shape s = sphere(1m, 250, 202);
  output s;
}
"""
    rep_100k = GeometryEvaluator().evaluate(compiler.compile_source(sphere_100k_src))
    with tempfile.TemporaryDirectory() as td:
        glb_out = Path(td) / "s100k.glb"
        b["glb_export_100k_tris"] = {
            "triangles": rep_100k.total_triangles,
            **_bench(lambda: export_glb(rep_100k, glb_out), runs=5),
        }

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    results["peak_rss_mb"] = round(rss_mb, 2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

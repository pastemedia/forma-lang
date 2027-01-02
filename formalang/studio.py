"""FormaStudio v0.3 live editing session, undo/redo transaction stack, loopback HTTP server, and interactive HTML."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from .diagnostics import FormaError
from .eval import EvaluationReport, GeometryEvaluator
from .export import _slot_color, export_glb
from .geometry import collect_meshes
from .patch import preview_patch, source_revision_id
from .sema import SemanticCompiler


class FormaStudioSession:
    """Source-authoritative live editing session with transactional .formapatch.json and undo/redo history."""

    def __init__(self, source_path: Path, entry: Optional[str] = None):
        self.source_path = source_path
        self.entry = entry
        self.compiler = SemanticCompiler()
        self.evaluator = GeometryEvaluator()
        self.history: List[str] = [source_path.read_text(encoding="utf-8")]
        self.cursor: int = 0

    @property
    def current_source(self) -> str:
        return self.history[self.cursor]

    @property
    def current_revision(self) -> str:
        return source_revision_id(self.current_source)

    def evaluate_current(self) -> Dict[str, Any]:
        fir = self.compiler.compile_source(
            self.current_source,
            filename=str(self.source_path),
            entry=self.entry,
            project_root=self.source_path.parent,
        )
        rep = self.evaluator.evaluate(fir)
        return self._serialize_scene(rep, self.current_source)

    def apply_parameter_edit(self, parameter: str, number: float, unit: str, persist: bool = True) -> Dict[str, Any]:
        patch_doc = {
            "schema": "forma.patch/0.1",
            "base_revision": self.current_revision,
            "operations": [
                {
                    "op": "set_parameter",
                    "model": self.entry,
                    "parameter": parameter,
                    "value": {"number": number, "unit": unit},
                }
            ],
        }
        prev = preview_patch(
            self.current_source,
            patch_doc,
            filename=str(self.source_path),
            entry=self.entry,
            evaluator=self.evaluator,
        )
        # Truncate redo stack and commit new revision
        self.history = self.history[: self.cursor + 1]
        self.history.append(prev.patched_source)
        self.cursor += 1
        if persist:
            tmp = self.source_path.with_suffix(self.source_path.suffix + ".tmp")
            tmp.write_text(prev.patched_source, encoding="utf-8")
            tmp.replace(self.source_path)
        scene = self._serialize_scene(prev.after_report, prev.patched_source)
        scene["unified_diff"] = prev.unified_diff
        scene["patch"] = patch_doc
        return scene

    def undo(self, persist: bool = True) -> Dict[str, Any]:
        if self.cursor > 0:
            self.cursor -= 1
            if persist:
                self.source_path.write_text(self.current_source, encoding="utf-8")
        return self.evaluate_current()

    def redo(self, persist: bool = True) -> Dict[str, Any]:
        if self.cursor + 1 < len(self.history):
            self.cursor += 1
            if persist:
                self.source_path.write_text(self.current_source, encoding="utf-8")
        return self.evaluate_current()

    def _serialize_scene(self, rep: EvaluationReport, source_text: str) -> Dict[str, Any]:
        meshes = collect_meshes(rep.output)
        parts = []
        for idx, m in enumerate(meshes):
            slot = m.slot_names[0] if m.slot_names else "default"
            rgba = _slot_color(slot)
            parts.append(
                {
                    "name": m.name or f"part_{idx}",
                    "stable_id": m.stable_id,
                    "slot": slot,
                    "color": [int(c * 255) for c in rgba[:3]],
                    "vertices": [[round(float(x), 6) for x in v] for v in m.vertices],
                    "indices": [[int(a), int(b), int(c)] for a, b, c in m.indices],
                }
            )
        return {
            "model_name": rep.fir.model_name,
            "revision": source_revision_id(source_text),
            "can_undo": self.cursor > 0,
            "can_redo": self.cursor + 1 < len(self.history),
            "representation": rep.representation,
            "bounds_min": list(rep.bounds_min),
            "bounds_max": list(rep.bounds_max),
            "volume_mm3": round(rep.volume_m3 * 1e9, 3),
            "total_vertices": rep.total_vertices,
            "total_triangles": rep.total_triangles,
            "graph_hash": rep.fir.graph_hash[:16],
            "cache_hits": rep.cache_hits,
            "cache_misses": rep.cache_misses,
            "parameters": rep.fir.parameters,
            "sockets": rep.fir.sockets,
            "topology": rep.topology.to_dict() if rep.topology else None,
            "parts": parts,
            "source": source_text,
        }


def _render_standalone_studio_html() -> str:
    """Return the 100% offline, interactive FormaStudio WebGL 3D HTML workspace (zero CDN)."""
    from . import __version__
    from .preview import WEBGL_VIEWPORT_JS

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FormaStudio v{__version__} — Interactive Parametric WebGL 3D Workspace</title>
<style>
  :root {{
    --bg: #0c1016; --panel: #141a22; --card: #10151c; --border: #253040;
    --text: #e6edf3; --muted: #8b949e; --accent: #4ea1ff; --ok: #3fb950; --warn: #d29922;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); display: grid; grid-template-columns: 300px 1fr 340px; height: 100vh; overflow: hidden; }}
  .panel {{ background: var(--panel); border-right: 1px solid var(--border); padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }}
  .panel.right {{ border-right: none; border-left: 1px solid var(--border); }}
  h1 {{ font-size: 15px; font-weight: 600; }}
  h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 8px; }}
  .badge {{ display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 99px; background: #1a3324; color: var(--ok); border: 1px solid #2b5c3b; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; }}
  .kv {{ display: flex; justify-content: space-between; padding: 3px 0; border-bottom: 1px solid #1b222c; }}
  .kv:last-child {{ border-bottom: none; }}
  .kv span:first-child {{ color: var(--muted); }}
  .slider-row {{ margin-bottom: 10px; }}
  .slider-head {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }}
  input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
  .viewport {{ position: relative; background: radial-gradient(circle at 50% 45%, #1a2330 0%, #0b0f14 100%); }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .toolbar {{ position: absolute; top: 12px; left: 12px; display: flex; gap: 6px; flex-wrap: wrap; background: rgba(20,26,34,0.92); border: 1px solid var(--border); padding: 6px; border-radius: 8px; z-index: 2; }}
  button {{ background: #1f2834; color: var(--text); border: 1px solid #303e50; padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: #1b3b60; border-color: var(--accent); color: #fff; }}
  button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .hint {{ position: absolute; bottom: 12px; left: 12px; font-size: 11px; color: var(--muted); background: rgba(12,16,22,0.85); padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); z-index: 2; }}
  pre {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; line-height: 1.45; color: #c9d1d9; white-space: pre-wrap; word-break: break-word; max-height: 220px; overflow: auto; }}
  .row-btns {{ display: flex; gap: 6px; }}
</style>
</head>
<body>
  <aside class="panel">
    <div>
      <h1>FormaStudio v{__version__}</h1>
      <div style="margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span class="badge" id="renderer-badge">WebGL 3D</span>
        <span style="font-size:12px;color:var(--muted);" id="model-label">designer_desk.forma</span>
      </div>
    </div>

    <div class="card">
      <h2>Live Parameters (Transacts Patch)</h2>
      <div id="sliders-box">
        <div class="slider-row">
          <div class="slider-head"><span>width</span><strong id="val-width">1400 mm</strong></div>
          <input id="p-width" type="range" min="800" max="2200" step="20" value="1400">
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>depth</span><strong id="val-depth">700 mm</strong></div>
          <input id="p-depth" type="range" min="450" max="1100" step="10" value="700">
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>height</span><strong id="val-height">750 mm</strong></div>
          <input id="p-height" type="range" min="550" max="1050" step="10" value="750">
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>top_t (thickness)</span><strong id="val-thick">32 mm</strong></div>
          <input id="p-thick" type="range" min="18" max="60" step="2" value="32">
        </div>
        <div class="slider-row">
          <div class="slider-head"><span>bot_w (leg taper)</span><strong id="val-taper">30 mm</strong></div>
          <input id="p-taper" type="range" min="18" max="54" step="2" value="30">
        </div>
      </div>
      <div class="row-btns">
        <button id="btn-undo" disabled>Undo</button>
        <button id="btn-redo" disabled>Redo</button>
        <button id="btn-reset">Reset</button>
      </div>
    </div>

    <div class="card">
      <h2>Live Metrics (Canonical Z-up)</h2>
      <div class="kv"><span>Dimensions (mm)</span><strong id="m-dim"></strong></div>
      <div class="kv"><span>Volume (cm³)</span><strong id="m-vol"></strong></div>
      <div class="kv"><span>Est. Mass (Oak 0.72 g/cm³)</span><strong id="m-mass"></strong></div>
      <div class="kv"><span>Parts / Triangles</span><strong id="m-tri"></strong></div>
      <div class="kv"><span>Socket: work_surface</span><strong id="m-sock"></strong></div>
      <div class="kv"><span>Topology</span><strong id="m-topo" style="color:var(--ok)">5/5 Watertight</strong></div>
    </div>
  </aside>

  <main class="viewport">
    <div class="toolbar">
      <button id="btn-shaded" class="active">Shaded</button>
      <button id="btn-wire">Wireframe</button>
      <button id="btn-ortho">Ortho</button>
      <button id="btn-iso">Iso</button>
      <button id="btn-top">Top (+Z)</button>
      <button id="btn-front">Front (-Y)</button>
      <button id="btn-side">Side (+X)</button>
    </div>
    <canvas id="cv" role="img" aria-label="FormaStudio interactive WebGL 3D CAD viewport (Z-up)"></canvas>
    <div class="hint">Drag: Orbit &nbsp;|&nbsp; Shift+Drag: Pan &nbsp;|&nbsp; Wheel: Zoom &nbsp;|&nbsp; Hardware WebGL + Live .formapatch.json sync</div>
  </main>

  <aside class="panel right">
    <div class="card">
      <h2>Authoritative .forma Source</h2>
      <pre id="src-box"></pre>
    </div>
    <div class="card">
      <h2>FIR Modifier Graph &amp; Export</h2>
      <pre id="dag-box">top: bevel(box) -> MeshSolid
leg_x4: loft(polygon, polygon) -> MeshSolid
output: group(5) -> Watertight
$ forma export model.forma --format glb
$ forma export model.forma --format step --prefer-occt
$ forma metrology model.forma --json
$ forma solve-param model.forma --param width --metric mass_g --target 18000 --min 900 --max 2000</pre>
    </div>
    <div class="card" style="flex:1;">
      <h2>Generated .formapatch.json</h2>
      <pre id="patch-box"></pre>
    </div>
  </aside>

<script>
{WEBGL_VIEWPORT_JS}

const DEFAULTS = {{ width: 1400, depth: 700, height: 750, thick: 32, taper: 30 }};
let state = {{ ...DEFAULTS }};
let historyStack = [{{ ...DEFAULTS }}];
let cursor = 0;
let liveApi = false;

const cam = {{ yaw: -0.68, pitch: 0.44, zoom: 1.0, panX: 0, panY: 0, mode: 'shaded', ortho: false, highlightIdx: -1 }};
const vp = createFormaViewport(document.getElementById('cv'), document.getElementById('renderer-badge'));
const cv = vp.canvas;

function makeFrustum(x0, y0, z0, z1, botW, topW, color) {{
  const hb = botW / 2000, ht = topW / 2000;
  const cx = x0 / 1000, cy = y0 / 1000, za = z0 / 1000, zb = z1 / 1000;
  const v = [
    [cx-hb, cy-hb, za], [cx+hb, cy-hb, za], [cx+hb, cy+hb, za], [cx-hb, cy+hb, za],
    [cx-ht, cy-ht, zb], [cx+ht, cy-ht, zb], [cx+ht, cy+ht, zb], [cx-ht, cy+ht, zb]
  ];
  const f = [
    [0,2,1],[0,3,2], [4,5,6],[4,6,7],
    [0,1,5],[0,5,4], [2,3,7],[2,7,6],
    [1,2,6],[1,6,5], [3,0,4],[3,4,7]
  ];
  return {{ v, f, color }};
}}

function buildDesk(s) {{
  const legH = s.height - s.thick;
  const ox = s.width / 2 - 75;
  const oy = s.depth / 2 - 75;
  const parts = [];
  parts.push(makeFrustum(0, 0, legH, s.height, s.width, s.width, [173, 128, 79]));
  const legCol = [138, 96, 58];
  parts.push(makeFrustum( ox,  oy, 0, legH, s.taper, 54, legCol));
  parts.push(makeFrustum(-ox,  oy, 0, legH, s.taper, 54, legCol));
  parts.push(makeFrustum(-ox, -oy, 0, legH, s.taper, 54, legCol));
  parts.push(makeFrustum( ox, -oy, 0, legH, s.taper, 54, legCol));
  const hy = s.depth / 2000;
  for (let i = 0; i < 8; i++) parts[0].v[i][1] = (i % 4 < 2) ? -hy : hy;
  return parts;
}}

function updateStandaloneUI() {{
  document.getElementById('val-width').textContent = `${{state.width}} mm`;
  document.getElementById('val-depth').textContent = `${{state.depth}} mm`;
  document.getElementById('val-height').textContent = `${{state.height}} mm`;
  document.getElementById('val-thick').textContent = `${{state.thick}} mm`;
  document.getElementById('val-taper').textContent = `${{state.taper}} mm`;
  document.getElementById('p-width').value = state.width;
  document.getElementById('p-depth').value = state.depth;
  document.getElementById('p-height').value = state.height;
  document.getElementById('p-thick').value = state.thick;
  document.getElementById('p-taper').value = state.taper;
  document.getElementById('btn-undo').disabled = cursor <= 0;
  document.getElementById('btn-redo').disabled = cursor >= historyStack.length - 1;

  const legH = state.height - state.thick;
  const topVol = state.width * state.depth * state.thick;
  const a1 = state.taper * state.taper, a2 = 54 * 54;
  const legVol = (legH / 3) * (a1 + a2 + Math.sqrt(a1 * a2));
  const totalCm3 = (topVol + 4 * legVol) / 1000;
  const massG = totalCm3 * 0.72;

  document.getElementById('m-dim').textContent = `${{state.width}} × ${{state.depth}} × ${{state.height}}`;
  document.getElementById('m-vol').textContent = totalCm3.toFixed(1);
  document.getElementById('m-mass').textContent = `${{(massG / 1000).toFixed(2)}} kg (${{massG.toFixed(0)}} g)`;
  document.getElementById('m-tri').textContent = `5 parts / 60 tris`;
  document.getElementById('m-sock').textContent = `(0, 0, ${{state.height}}mm)`;

  document.getElementById('src-box').textContent = `@version 1.3;
import "furniture_lib.forma" as furn;

model designer_desk {{
  param width: length = ${{state.width}}mm;
  param depth: length = ${{state.depth}}mm;
  param height: length = ${{state.height}}mm;

  let top_t = ${{state.thick}}mm;
  let leg_h = height - top_t;
  shape top = move(
    furn.beveled_panel(width=width, depth=depth, thick=top_t, chamfer=4mm),
    (0mm, 0mm, leg_h + top_t / 2)
  );
  shape leg_proto = furn.tapered_leg(height=leg_h, top_w=54mm, bot_w=${{state.taper}}mm);
  ...
  socket work_surface = (0mm, 0mm, height);
  output desk;
}}`;

  const ops = [];
  for (const k of ['width', 'depth', 'height']) {{
    if (state[k] !== DEFAULTS[k]) {{
      ops.push({{ op: "set_parameter", model: "designer_desk", parameter: k, value: {{ number: state[k], unit: "mm" }} }});
    }}
  }}
  document.getElementById('patch-box').textContent = JSON.stringify({{
    schema: "forma.patch/0.1",
    base_revision: `rev:${{cursor}}`,
    operations: ops.length ? ops : [{{ op: "set_parameter", model: "designer_desk", parameter: "width", value: {{ number: state.width, unit: "mm" }} }}]
  }}, null, 2);

  const center = [0, 0, state.height / 2000];
  const radius = Math.max(0.6, Math.hypot(state.width, state.depth, state.height) / 1700);
  vp.setScene(buildDesk(state), center, radius, -1);
  vp.render(cam);
}}

function applyLiveScene(sc) {{
  document.getElementById('model-label').textContent = `${{sc.model_name}} (${{sc.revision.slice(0, 12)}})`;
  document.getElementById('btn-undo').disabled = !sc.can_undo;
  document.getElementById('btn-redo').disabled = !sc.can_redo;
  const bmin = sc.bounds_min, bmax = sc.bounds_max;
  const dx = ((bmax[0]-bmin[0])*1000).toFixed(1);
  const dy = ((bmax[1]-bmin[1])*1000).toFixed(1);
  const dz = ((bmax[2]-bmin[2])*1000).toFixed(1);
  const cm3 = sc.volume_mm3 / 1000.0;
  document.getElementById('m-dim').textContent = `${{dx}} × ${{dy}} × ${{dz}}`;
  document.getElementById('m-vol').textContent = cm3.toFixed(2);
  document.getElementById('m-mass').textContent = `${{(cm3 * 0.72).toFixed(1)}} g`;
  document.getElementById('m-tri').textContent = `${{sc.parts.length}} parts / ${{sc.total_triangles}} tris`;
  const sockNames = Object.keys(sc.sockets || {{}});
  document.getElementById('m-sock').textContent = sockNames.length ? sockNames.join(', ') : '—';
  document.getElementById('m-topo').textContent = sc.topology ? (sc.topology.is_watertight ? 'Watertight' : 'Mesh') : sc.representation;
  document.getElementById('src-box').textContent = sc.source || '';
  if (sc.patch) document.getElementById('patch-box').textContent = JSON.stringify(sc.patch, null, 2);

  const sbox = document.getElementById('sliders-box');
  sbox.innerHTML = '';
  Object.entries(sc.parameters || {{}}).forEach(([pname, pinfo]) => {{
    if (pinfo.type !== 'length') return;
    const mm = Math.round(pinfo.value * 1000 * 100) / 100;
    const lo = Math.max(1, Math.round(mm * 0.25));
    const hi = Math.max(lo + 10, Math.round(mm * 2.5));
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML = `<div class="slider-head"><span>${{pname}}</span><strong>${{mm}} mm</strong></div>
      <input type="range" min="${{lo}}" max="${{hi}}" step="1" value="${{mm}}">`;
    const inp = row.querySelector('input');
    const lbl = row.querySelector('strong');
    inp.addEventListener('input', () => {{ lbl.textContent = `${{inp.value}} mm`; }});
    inp.addEventListener('change', async () => {{
      const r = await fetch('/api/patch', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ parameter: pname, number: Number(inp.value), unit: 'mm' }})
      }});
      if (r.ok) applyLiveScene(await r.json());
    }});
    sbox.appendChild(row);
  }});

  const center = [(bmin[0]+bmax[0])/2, (bmin[1]+bmax[1])/2, (bmin[2]+bmax[2])/2];
  const radius = Math.max(1e-4, Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]) * 0.55);
  vp.setScene(sc.parts, center, radius, -1);
  vp.render(cam);
}}

function commitState() {{
  historyStack = historyStack.slice(0, cursor + 1);
  historyStack.push({{ ...state }});
  cursor = historyStack.length - 1;
  updateStandaloneUI();
}}

['width', 'depth', 'height', 'thick', 'taper'].forEach(k => {{
  const el = document.getElementById('p-' + k);
  el.addEventListener('input', () => {{ if (!liveApi) {{ state[k] = Number(el.value); updateStandaloneUI(); }} }});
  el.addEventListener('change', () => {{ if (!liveApi) commitState(); }});
}});
document.getElementById('btn-undo').onclick = async () => {{
  if (liveApi) {{
    const r = await fetch('/api/undo', {{ method: 'POST', body: '{{}}' }});
    if (r.ok) applyLiveScene(await r.json());
    return;
  }}
  if (cursor > 0) {{ cursor--; state = {{ ...historyStack[cursor] }}; updateStandaloneUI(); }}
}};
document.getElementById('btn-redo').onclick = async () => {{
  if (liveApi) {{
    const r = await fetch('/api/redo', {{ method: 'POST', body: '{{}}' }});
    if (r.ok) applyLiveScene(await r.json());
    return;
  }}
  if (cursor < historyStack.length - 1) {{ cursor++; state = {{ ...historyStack[cursor] }}; updateStandaloneUI(); }}
}};
document.getElementById('btn-reset').onclick = async () => {{
  if (liveApi) {{
    const r = await fetch('/api/state');
    if (r.ok) applyLiveScene(await r.json());
    return;
  }}
  state = {{ ...DEFAULTS }};
  commitState();
}};

let drag = false, lx = 0, ly = 0;
cv.addEventListener('mousedown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = false);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (e.shiftKey) {{ cam.panX += dx; cam.panY += dy; }}
  else {{ cam.yaw += dx * 0.008; cam.pitch = Math.max(-1.56, Math.min(1.56, cam.pitch + dy * 0.008)); }}
  vp.render(cam);
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  cam.zoom = Math.max(0.2, Math.min(10, cam.zoom * (e.deltaY > 0 ? 0.9 : 1.11)));
  vp.render(cam);
}}, {{ passive: false }});
document.getElementById('btn-shaded').onclick = e => {{ cam.mode='shaded'; e.target.classList.add('active'); document.getElementById('btn-wire').classList.remove('active'); vp.render(cam); }};
document.getElementById('btn-wire').onclick = e => {{ cam.mode='wire'; e.target.classList.add('active'); document.getElementById('btn-shaded').classList.remove('active'); vp.render(cam); }};
document.getElementById('btn-ortho').onclick = e => {{ cam.ortho=!cam.ortho; e.target.classList.toggle('active', cam.ortho); vp.render(cam); }};
document.getElementById('btn-iso').onclick = () => {{ cam.yaw=-0.68; cam.pitch=0.44; cam.zoom=1; cam.panX=0; cam.panY=0; vp.render(cam); }};
document.getElementById('btn-top').onclick = () => {{ cam.yaw=0; cam.pitch=1.56; vp.render(cam); }};
document.getElementById('btn-front').onclick = () => {{ cam.yaw=0; cam.pitch=0; vp.render(cam); }};
document.getElementById('btn-side').onclick = () => {{ cam.yaw=-Math.PI/2; cam.pitch=0; vp.render(cam); }};

window.addEventListener('resize', () => vp.render(cam));
updateStandaloneUI();
if (typeof location !== 'undefined' && location.protocol.startsWith('http')) {{
  fetch('/api/state').then(r => r.ok ? r.json() : null).then(sc => {{
    if (sc && sc.parts) {{ liveApi = true; applyLiveScene(sc); }}
  }}).catch(() => {{}});
}}
</script>
</body>
</html>
"""


def generate_standalone_studio_html(out_html: Path) -> Path:
    """
    Generates a 100% offline, interactive FormaStudio HTML workspace with live parametric
    rebuilding, .formapatch.json generator, undo/redo history, and WebGL Z-up 3D viewport (zero CDN).
    """
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(_render_standalone_studio_html(), encoding="utf-8")
    return out_html


def create_studio_server(source_path: Path, entry: Optional[str] = None, port: int = 8765) -> HTTPServer:
    """Create a loopback-only (127.0.0.1) FormaStudio v1.3.0 HTTP API & UI server."""
    session = FormaStudioSession(source_path, entry=entry)
    max_body_bytes = 1024 * 1024  # 1 MiB request cap
    ui_bytes = _render_standalone_studio_html().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/api/state":
                try:
                    self._send_json(200, session.evaluate_current())
                except FormaError as exc:
                    self._send_json(400, {"error": exc.diagnostic.to_dict()})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(ui_bytes)))
            self.end_headers()
            self.wfile.write(ui_bytes)

        def do_POST(self) -> None:
            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if clen < 0 or clen > max_body_bytes:
                self._send_json(413, {"error": f"Request body exceeds {max_body_bytes} bytes limit"})
                return
            try:
                raw_body = self.rfile.read(clen).decode("utf-8") if clen > 0 else ""
                body = json.loads(raw_body) if raw_body.strip() else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": f"Malformed JSON request: {exc}"})
                return
            try:
                if self.path == "/api/patch":
                    if not all(k in body for k in ("parameter", "number", "unit")):
                        self._send_json(400, {"error": "Missing required fields: parameter, number, unit"})
                        return
                    res = session.apply_parameter_edit(str(body["parameter"]), float(body["number"]), str(body["unit"]))
                    self._send_json(200, res)
                elif self.path == "/api/undo":
                    self._send_json(200, session.undo())
                elif self.path == "/api/redo":
                    self._send_json(200, session.redo())
                else:
                    self._send_json(404, {"error": "Not found"})
            except FormaError as exc:
                self._send_json(400, {"error": exc.diagnostic.to_dict()})
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def serve_studio(source_path: Path, entry: Optional[str] = None, port: int = 8765) -> None:
    """Start a loopback-only (127.0.0.1) FormaStudio v1.3.0 HTTP API & UI server."""
    server = create_studio_server(source_path, entry=entry, port=port)
    print(f"FormaStudio v1.3.0 listening on http://127.0.0.1:{port} (loopback only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

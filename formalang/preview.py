"""Offline interactive 3D FormaStudio HTML preview generator (zero external CDN dependencies)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .eval import EvaluationReport
from .export import _slot_color
from .geometry import collect_meshes


def generate_html_preview(report: EvaluationReport, out_html: Path, source_text: str = "") -> Path:
    """Writes a self-contained offline 3D interactive HTML viewer for any evaluated FormaLang model."""
    meshes = collect_meshes(report.output)
    parts_payload: List[Dict[str, Any]] = []
    for idx, m in enumerate(meshes):
        slot = m.slot_names[0] if m.slot_names else "default"
        rgba = _slot_color(slot)
        parts_payload.append(
            {
                "name": m.name or f"part_{idx}",
                "stable_id": m.stable_id,
                "slot": slot,
                "color": [int(c * 255) for c in rgba[:3]],
                "vertices": [[round(float(x), 6) for x in v] for v in m.vertices],
                "indices": [[int(a), int(b), int(c)] for a, b, c in m.indices],
            }
        )

    scene_data = {
        "model_name": report.fir.model_name,
        "representation": report.representation,
        "bounds_min": list(report.bounds_min),
        "bounds_max": list(report.bounds_max),
        "volume_mm3": round(report.volume_m3 * 1e9, 3),
        "total_vertices": report.total_vertices,
        "total_triangles": report.total_triangles,
        "graph_hash": report.fir.graph_hash[:16],
        "parameters": report.fir.parameters,
        "topology": report.topology.to_dict() if report.topology else None,
        "parts": parts_payload,
        "source": source_text,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FormaStudio Preview — {report.fir.model_name}</title>
<style>
  :root {{
    --bg: #0f1318; --panel: #161c24; --border: #26303d;
    --text: #e6edf3; --muted: #8b949e; --accent: #4ea1ff; --ok: #3fb950;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); display: grid; grid-template-columns: 280px 1fr 300px; height: 100vh; overflow: hidden; }}
  .panel {{ background: var(--panel); border-right: 1px solid var(--border); padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }}
  .panel.right {{ border-right: none; border-left: 1px solid var(--border); }}
  h1 {{ font-size: 15px; font-weight: 600; letter-spacing: 0.02em; }}
  h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }}
  .badge {{ display: inline-block; font-size: 11px; padding: 2px 7px; border-radius: 99px; background: #1f3326; color: var(--ok); border: 1px solid #2d5a3a; }}
  .card {{ background: #11161d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; }}
  .kv {{ display: flex; justify-content: space-between; padding: 3px 0; border-bottom: 1px solid #1c2430; }}
  .kv:last-child {{ border-bottom: none; }}
  .kv span:first-child {{ color: var(--muted); }}
  .part-item {{ display: flex; align-items: center; gap: 8px; padding: 5px 6px; border-radius: 6px; font-size: 12px; cursor: pointer; }}
  .part-item:hover {{ background: #1e2632; }}
  .swatch {{ width: 11px; height: 11px; border-radius: 3px; flex-shrink: 0; }}
  .viewport-wrap {{ position: relative; display: flex; flex-direction: column; background: radial-gradient(circle at 50% 45%, #1c2430 0%, #0d1117 100%); }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .toolbar {{ position: absolute; top: 12px; left: 12px; display: flex; gap: 6px; background: rgba(22,28,36,0.9); border: 1px solid var(--border); padding: 6px; border-radius: 8px; }}
  button {{ background: #212a36; color: var(--text); border: 1px solid #324052; padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: #1c3a5e; border-color: var(--accent); color: #fff; }}
  .hint {{ position: absolute; bottom: 12px; left: 12px; font-size: 11px; color: var(--muted); background: rgba(15,19,24,0.8); padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border); }}
  pre {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; line-height: 1.45; color: #c9d1d9; white-space: pre-wrap; word-break: break-word; max-height: 360px; overflow: auto; }}
</style>
</head>
<body>
  <aside class="panel">
    <div>
      <h1>FormaStudio Preview</h1>
      <div style="margin-top:6px;display:flex;gap:6px;align-items:center;">
        <span class="badge">v0.1 Offline</span>
        <span style="font-size:12px;color:var(--muted);">{report.fir.model_name}</span>
      </div>
    </div>
    <div class="card">
      <h2>Model Metrics (Z-up SI)</h2>
      <div class="kv"><span>Representation</span><strong id="m-rep"></strong></div>
      <div class="kv"><span>Dimensions (mm)</span><strong id="m-dim"></strong></div>
      <div class="kv"><span>Volume (mm³)</span><strong id="m-vol"></strong></div>
      <div class="kv"><span>Triangles</span><strong id="m-tri"></strong></div>
      <div class="kv"><span>Vertices</span><strong id="m-vrt"></strong></div>
      <div class="kv"><span>Watertight</span><strong id="m-wt"></strong></div>
      <div class="kv"><span>FIR Hash</span><code id="m-hash"></code></div>
    </div>
    <div class="card">
      <h2>Scene Tree ({len(parts_payload)} parts)</h2>
      <div id="part-list"></div>
    </div>
  </aside>

  <main class="viewport-wrap">
    <div class="toolbar">
      <button id="btn-shaded" class="active">Shaded</button>
      <button id="btn-wire">Wireframe</button>
      <button id="btn-ortho">Ortho</button>
      <button id="btn-iso">Reset Iso</button>
      <button id="btn-top">Top (+Z)</button>
      <button id="btn-front">Front (-Y)</button>
    </div>
    <canvas id="cv"></canvas>
    <div class="hint">Drag: Orbit &nbsp;|&nbsp; Shift+Drag: Pan &nbsp;|&nbsp; Wheel: Zoom &nbsp;|&nbsp; Canonical Z-up</div>
  </main>

  <aside class="panel right">
    <div class="card">
      <h2>Parameters</h2>
      <div id="param-list"></div>
    </div>
    <div class="card" style="flex:1;">
      <h2>FormaLang Source</h2>
      <pre id="src-view"></pre>
    </div>
  </aside>

<script>
const SCENE = {json.dumps(scene_data)};

// Populate UI
const bmin = SCENE.bounds_min, bmax = SCENE.bounds_max;
const dx = ((bmax[0]-bmin[0])*1000).toFixed(1);
const dy = ((bmax[1]-bmin[1])*1000).toFixed(1);
const dz = ((bmax[2]-bmin[2])*1000).toFixed(1);
document.getElementById('m-rep').textContent = SCENE.representation;
document.getElementById('m-dim').textContent = `${{dx}} × ${{dy}} × ${{dz}}`;
document.getElementById('m-vol').textContent = SCENE.volume_mm3.toLocaleString();
document.getElementById('m-tri').textContent = SCENE.total_triangles.toLocaleString();
document.getElementById('m-vrt').textContent = SCENE.total_vertices.toLocaleString();
document.getElementById('m-wt').textContent = SCENE.topology ? (SCENE.topology.is_watertight ? 'Yes (Manifold)' : 'Open') : 'Group Assembly';
document.getElementById('m-hash').textContent = SCENE.graph_hash;
document.getElementById('src-view').textContent = SCENE.source || '// Source not embedded';

const plist = document.getElementById('part-list');
SCENE.parts.forEach((p, idx) => {{
  const el = document.createElement('div');
  el.className = 'part-item';
  el.innerHTML = `<span class="swatch" style="background:rgb(${{p.color.join(',')}})"></span>
    <span style="flex:1">${{p.name}}</span><span style="color:var(--muted)">${{p.slot}}</span>`;
  el.onclick = () => {{ highlightIdx = (highlightIdx === idx ? -1 : idx); render(); }};
  plist.appendChild(el);
}});

const paramEl = document.getElementById('param-list');
Object.entries(SCENE.parameters).forEach(([k, v]) => {{
  const row = document.createElement('div');
  row.className = 'kv';
  const valStr = v.type === 'length' ? `${{(v.value*1000).toFixed(2)}} mm` : String(v.value);
  row.innerHTML = `<span>${{k}} (${{v.type}})</span><strong>${{valStr}}</strong>`;
  paramEl.appendChild(row);
}});

// Offline 3D software renderer (Z-up right-handed)
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let yaw = -0.68, pitch = 0.48, zoom = 1.0, panX = 0, panY = 0;
let mode = 'shaded', ortho = false, highlightIdx = -1;

const center = [(bmin[0]+bmax[0])/2, (bmin[1]+bmax[1])/2, (bmin[2]+bmax[2])/2];
const radius = Math.max(1e-4, Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]) * 0.55);

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr;
  cv.height = cv.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}}
window.addEventListener('resize', resize);

function project(v, w, h) {{
  const x = v[0] - center[0], y = v[1] - center[1], z = v[2] - center[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // Rotate around Z (yaw), then X (pitch) so Z is up
  const rx = cy * x - sy * y;
  const ry = sy * x + cy * y;
  const rz = z;
  const px = rx;
  const py = cp * rz - sp * ry;
  const pz = sp * rz + cp * ry;

  const scaleBase = Math.min(w, h) * 0.40 * zoom / radius;
  if (ortho) {{
    return [w/2 + panX + px * scaleBase, h/2 + panY - py * scaleBase, pz];
  }}
  const dist = radius * 3.2;
  const f = dist / Math.max(0.05 * radius, dist - pz);
  return [w/2 + panX + px * scaleBase * f, h/2 + panY - py * scaleBase * f, pz];
}}

function render() {{
  const w = cv.clientWidth, h = cv.clientHeight;
  ctx.clearRect(0, 0, w, h);

  // Draw Z=0 ground grid
  ctx.strokeStyle = 'rgba(139,148,158,0.16)';
  ctx.lineWidth = 1;
  const step = Math.pow(10, Math.floor(Math.log10(radius * 0.4)));
  const gCount = 6;
  for (let i = -gCount; i <= gCount; i++) {{
    const p1 = project([center[0] + i*step, center[1] - gCount*step, 0], w, h);
    const p2 = project([center[0] + i*step, center[1] + gCount*step, 0], w, h);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    const q1 = project([center[0] - gCount*step, center[1] + i*step, 0], w, h);
    const q2 = project([center[0] + gCount*step, center[1] + i*step, 0], w, h);
    ctx.beginPath(); ctx.moveTo(q1[0], q1[1]); ctx.lineTo(q2[0], q2[1]); ctx.stroke();
  }}

  const light = [0.45, -0.55, 0.70];
  const tris = [];
  SCENE.parts.forEach((p, pidx) => {{
    const pts = p.vertices.map(v => project(v, w, h));
    for (const t of p.indices) {{
      const a = p.vertices[t[0]], b = p.vertices[t[1]], c = p.vertices[t[2]];
      const pa = pts[t[0]], pb = pts[t[1]], pc = pts[t[2]];
      const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2];
      const vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
      let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const ndl = Math.max(0.18, Math.abs(nx*light[0] + ny*light[1] + nz*light[2]) * 0.82 + 0.18);
      const depth = (pa[2] + pb[2] + pc[2]) / 3;
      tris.push({{ pa, pb, pc, depth, col: p.color, ndl, hi: (highlightIdx === pidx) }});
    }}
  }});

  tris.sort((a, b) => a.depth - b.depth);
  for (const t of tris) {{
    ctx.beginPath();
    ctx.moveTo(t.pa[0], t.pa[1]);
    ctx.lineTo(t.pb[0], t.pb[1]);
    ctx.lineTo(t.pc[0], t.pc[1]);
    ctx.closePath();
    if (mode === 'shaded') {{
      const r = Math.min(255, Math.round((t.hi ? 78 : t.col[0]) * t.ndl));
      const g = Math.min(255, Math.round((t.hi ? 161 : t.col[1]) * t.ndl));
      const b = Math.min(255, Math.round((t.hi ? 255 : t.col[2]) * t.ndl));
      ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,0,0,0.14)';
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }} else {{
      ctx.strokeStyle = t.hi ? '#4ea1ff' : '#8ec5ff';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }}
  }}
}}

let drag = false, lx = 0, ly = 0;
cv.addEventListener('mousedown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = false);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  if (e.shiftKey) {{ panX += dx; panY += dy; }}
  else {{ yaw += dx * 0.008; pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * 0.008)); }}
  render();
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom *= (e.deltaY > 0 ? 0.9 : 1.11);
  zoom = Math.max(0.15, Math.min(12, zoom));
  render();
}}, {{ passive: false }});

document.getElementById('btn-shaded').onclick = e => {{ mode='shaded'; e.target.classList.add('active'); document.getElementById('btn-wire').classList.remove('active'); render(); }};
document.getElementById('btn-wire').onclick = e => {{ mode='wire'; e.target.classList.add('active'); document.getElementById('btn-shaded').classList.remove('active'); render(); }};
document.getElementById('btn-ortho').onclick = e => {{ ortho = !ortho; e.target.classList.toggle('active', ortho); render(); }};
document.getElementById('btn-iso').onclick = () => {{ yaw=-0.68; pitch=0.48; zoom=1; panX=0; panY=0; render(); }};
document.getElementById('btn-top').onclick = () => {{ yaw=0; pitch=1.55; render(); }};
document.getElementById('btn-front').onclick = () => {{ yaw=0; pitch=0; render(); }};
resize();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html

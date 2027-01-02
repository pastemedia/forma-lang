"""Offline interactive 3D FormaStudio HTML preview generator (WebGL2/WebGL1 + Canvas2D fallback, zero CDN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .eval import EvaluationReport
from .export import _slot_color
from .geometry import collect_meshes

# Shared zero-dependency WebGL2/WebGL1 hardware depth-buffered Z-up 3D viewport engine
# with automatic 2D Canvas software fallback for headless/restricted environments.
WEBGL_VIEWPORT_JS = r"""
function createFormaViewport(canvas, badgeEl) {
  let gl = null;
  let backend = 'Canvas2D Fallback';
  try {
    gl = canvas.getContext('webgl2', { antialias: true, depth: true })
      || canvas.getContext('webgl', { antialias: true, depth: true });
    if (gl) backend = (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext) ? 'WebGL2 3D' : 'WebGL 3D';
  } catch (_) { gl = null; }

  let prog = null, triBuf = null, lineBuf = null, gridBuf = null;
  let triCount = 0, lineCount = 0, gridCount = 0;
  let locs = null;

  if (gl) {
    const vsSrc = [
      'attribute vec3 aPos;',
      'attribute vec3 aNorm;',
      'attribute vec3 aCol;',
      'uniform mat4 uMVP;',
      'uniform mat3 uViewRot;',
      'varying vec3 vNorm;',
      'varying vec3 vCol;',
      'void main() {',
      '  vNorm = uViewRot * aNorm;',
      '  vCol = aCol;',
      '  gl_Position = uMVP * vec4(aPos, 1.0);',
      '}'
    ].join('\n');
    const fsSrc = [
      'precision mediump float;',
      'uniform float uUnlit;',
      'varying vec3 vNorm;',
      'varying vec3 vCol;',
      'void main() {',
      '  if (uUnlit > 0.5) { gl_FragColor = vec4(vCol, 1.0); return; }',
      '  vec3 n = normalize(vNorm);',
      '  vec3 l1 = normalize(vec3(0.45, 0.65, 0.62));',
      '  vec3 l2 = normalize(vec3(-0.55, -0.35, 0.45));',
      '  float d1 = max(0.0, abs(dot(n, l1)));',
      '  float d2 = max(0.0, abs(dot(n, l2))) * 0.32;',
      '  vec3 h = normalize(l1 + vec3(0.0, 0.0, 1.0));',
      '  float spec = pow(max(0.0, abs(dot(n, h))), 28.0) * 0.16;',
      '  vec3 lit = vCol * (0.22 + 0.72 * d1 + d2) + vec3(spec);',
      '  gl_FragColor = vec4(min(lit, vec3(1.0)), 1.0);',
      '}'
    ].join('\n');
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) { gl.deleteShader(sh); return null; }
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    if (vs && fs) {
      prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { prog = null; }
    }
    if (prog) {
      locs = {
        aPos: gl.getAttribLocation(prog, 'aPos'),
        aNorm: gl.getAttribLocation(prog, 'aNorm'),
        aCol: gl.getAttribLocation(prog, 'aCol'),
        uMVP: gl.getUniformLocation(prog, 'uMVP'),
        uViewRot: gl.getUniformLocation(prog, 'uViewRot'),
        uUnlit: gl.getUniformLocation(prog, 'uUnlit'),
      };
      triBuf = gl.createBuffer();
      lineBuf = gl.createBuffer();
      gridBuf = gl.createBuffer();
    } else {
      // Replace tainted canvas so 2D fallback context can be acquired cleanly
      const fresh = canvas.cloneNode(false);
      canvas.parentNode.replaceChild(fresh, canvas);
      canvas = fresh;
      gl = null;
      backend = 'Canvas2D Fallback';
    }
  }

  const ctx2d = gl ? null : canvas.getContext('2d');
  if (badgeEl) badgeEl.textContent = backend;

  let cachedParts = [];
  let cachedCenter = [0, 0, 0];
  let cachedRadius = 1.0;

  function buildGridBuffer(center, radius) {
    if (!gl) return;
    const step = Math.pow(10, Math.floor(Math.log10(Math.max(1e-4, radius * 0.4))));
    const gCount = 6;
    const out = [];
    const pushLine = (a, b, c) => {
      out.push(a[0], a[1], a[2], 0, 0, 1, c[0], c[1], c[2]);
      out.push(b[0], b[1], b[2], 0, 0, 1, c[0], c[1], c[2]);
    };
    const gc = [0.24, 0.29, 0.36];
    for (let i = -gCount; i <= gCount; i++) {
      pushLine([center[0] + i * step, center[1] - gCount * step, 0], [center[0] + i * step, center[1] + gCount * step, 0], gc);
      pushLine([center[0] - gCount * step, center[1] + i * step, 0], [center[0] + gCount * step, center[1] + i * step, 0], gc);
    }
    const ax = radius * 0.45;
    pushLine([0, 0, 0.0002], [ax, 0, 0.0002], [0.92, 0.32, 0.32]);
    pushLine([0, 0, 0.0002], [0, ax, 0.0002], [0.30, 0.82, 0.42]);
    pushLine([0, 0, 0.0002], [0, 0, ax], [0.32, 0.62, 1.00]);
    gridCount = out.length / 9;
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.STATIC_DRAW);
  }

  function setScene(parts, center, radius, highlightIdx) {
    cachedParts = parts;
    cachedCenter = center;
    cachedRadius = Math.max(1e-4, radius);
    if (!gl) return;
    const tris = [];
    const lines = [];
    parts.forEach((p, pidx) => {
      const hi = (highlightIdx === pidx);
      const cr = (hi ? 78 : p.color[0]) / 255;
      const cg = (hi ? 161 : p.color[1]) / 255;
      const cb = (hi ? 255 : p.color[2]) / 255;
      const wr = hi ? 0.31 : 0.56, wg = hi ? 0.63 : 0.77, wb = 1.0;
      const verts = p.vertices || p.v;
      const faces = p.indices || p.f;
      for (let i = 0; i < faces.length; i++) {
        const t = faces[i];
        const a = verts[t[0]], b = verts[t[1]], c = verts[t[2]];
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nl; ny /= nl; nz /= nl;
        tris.push(
          a[0], a[1], a[2], nx, ny, nz, cr, cg, cb,
          b[0], b[1], b[2], nx, ny, nz, cr, cg, cb,
          c[0], c[1], c[2], nx, ny, nz, cr, cg, cb
        );
        lines.push(
          a[0], a[1], a[2], 0, 0, 1, wr, wg, wb, b[0], b[1], b[2], 0, 0, 1, wr, wg, wb,
          b[0], b[1], b[2], 0, 0, 1, wr, wg, wb, c[0], c[1], c[2], 0, 0, 1, wr, wg, wb,
          c[0], c[1], c[2], 0, 0, 1, wr, wg, wb, a[0], a[1], a[2], 0, 0, 1, wr, wg, wb
        );
      }
    });
    triCount = tris.length / 9;
    lineCount = lines.length / 9;
    gl.bindBuffer(gl.ARRAY_BUFFER, triBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tris), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.DYNAMIC_DRAW);
    buildGridBuffer(cachedCenter, cachedRadius);
  }

  function computeMatrices(w, h, cam) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    // Right-handed Z-up view rotation (det = +1):
    //   x_eye =  cy*qx - sy*qy
    //   y_eye =  sp*(sy*qx + cy*qy) + cp*qz
    //   z_eye = -cp*(sy*qx + cy*qy) + sp*qz
    const r00 = cy,      r01 = -sy,     r02 = 0;
    const r10 = sp * sy, r11 = sp * cy, r12 = cp;
    const r20 = -cp * sy, r21 = -cp * cy, r22 = sp;
    const cx = cachedCenter[0], cy0 = cachedCenter[1], cz = cachedCenter[2];
    const dist = cachedRadius * 3.4;
    const tx = -(r00 * cx + r01 * cy0 + r02 * cz);
    const ty = -(r10 * cx + r11 * cy0 + r12 * cz);
    const tz = -(r20 * cx + r21 * cy0 + r22 * cz) - dist;

    const asp = Math.max(0.1, w / Math.max(1, h));
    const near = cachedRadius * 0.05;
    const far = cachedRadius * 24.0;
    const panNdcX = (2.0 * cam.panX) / Math.max(1, w);
    const panNdcY = (-2.0 * cam.panY) / Math.max(1, h);

    // Column-major 4x4 MVP
    const mvp = new Float32Array(16);
    if (cam.ortho) {
      const s = (0.84 * cam.zoom) / cachedRadius;
      const sx = s / asp, syP = s;
      const sz = -2.0 / (far - near);
      const oz = -(far + near) / (far - near);
      mvp[0] = sx * r00; mvp[4] = sx * r01; mvp[8]  = sx * r02; mvp[12] = sx * tx + panNdcX;
      mvp[1] = syP * r10; mvp[5] = syP * r11; mvp[9]  = syP * r12; mvp[13] = syP * ty + panNdcY;
      mvp[2] = sz * r20; mvp[6] = sz * r21; mvp[10] = sz * r22; mvp[14] = sz * tz + oz;
      mvp[3] = 0;        mvp[7] = 0;        mvp[11] = 0;        mvp[15] = 1;
    } else {
      const f = 2.6 * cam.zoom;
      const fx = f / asp, fy = f;
      const A = (far + near) / (near - far);
      const B = (2.0 * far * near) / (near - far);
      // w_clip = -z_eye; x_clip = fx*x_eye + panNdcX*w_clip
      mvp[0] = fx * r00 - panNdcX * r20;
      mvp[4] = fx * r01 - panNdcX * r21;
      mvp[8] = fx * r02 - panNdcX * r22;
      mvp[12] = fx * tx - panNdcX * tz;

      mvp[1] = fy * r10 - panNdcY * r20;
      mvp[5] = fy * r11 - panNdcY * r21;
      mvp[9] = fy * r12 - panNdcY * r22;
      mvp[13] = fy * ty - panNdcY * tz;

      mvp[2] = A * r20; mvp[6] = A * r21; mvp[10] = A * r22; mvp[14] = A * tz + B;
      mvp[3] = -r20;    mvp[7] = -r21;    mvp[11] = -r22;    mvp[15] = -tz;
    }
    const vrot = new Float32Array([r00, r10, r20, r01, r11, r21, r02, r12, r22]);
    return { mvp, vrot };
  }

  function bindInterleaved(buf) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const stride = 36;
    gl.enableVertexAttribArray(locs.aPos);
    gl.vertexAttribPointer(locs.aPos, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(locs.aNorm);
    gl.vertexAttribPointer(locs.aNorm, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(locs.aCol);
    gl.vertexAttribPointer(locs.aCol, 3, gl.FLOAT, false, stride, 24);
  }

  function project2D(v, w, h, cam) {
    const x = v[0] - cachedCenter[0], y = v[1] - cachedCenter[1], z = v[2] - cachedCenter[2];
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const rx = cy * x - sy * y, ry = sy * x + cy * y;
    const px = rx, py = sp * ry + cp * z, pz = -cp * ry + sp * z;
    const scaleBase = Math.min(w, h) * 0.42 * cam.zoom / cachedRadius;
    if (cam.ortho) return [w / 2 + cam.panX + px * scaleBase, h / 2 + cam.panY - py * scaleBase, pz];
    const dist = cachedRadius * 3.4;
    const f = dist / Math.max(0.05 * cachedRadius, dist - pz);
    return [w / 2 + cam.panX + px * scaleBase * f, h / 2 + cam.panY - py * scaleBase * f, pz];
  }

  function render(cam) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, canvas.clientWidth);
    const h = Math.max(1, canvas.clientHeight);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    if (gl) {
      gl.viewport(0, 0, pw, ph);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.clearColor(0.06, 0.08, 0.11, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);
      const { mvp, vrot } = computeMatrices(w, h, cam);
      gl.uniformMatrix4fv(locs.uMVP, false, mvp);
      gl.uniformMatrix3fv(locs.uViewRot, false, vrot);

      if (gridCount > 0) {
        gl.uniform1f(locs.uUnlit, 1.0);
        bindInterleaved(gridBuf);
        gl.drawArrays(gl.LINES, 0, gridCount);
      }
      if (cam.mode === 'shaded' && triCount > 0) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.0, 1.0);
        gl.uniform1f(locs.uUnlit, 0.0);
        bindInterleaved(triBuf);
        gl.drawArrays(gl.TRIANGLES, 0, triCount);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      } else if (lineCount > 0) {
        gl.uniform1f(locs.uUnlit, 1.0);
        bindInterleaved(lineBuf);
        gl.drawArrays(gl.LINES, 0, lineCount);
      }
      return;
    }
    // 2D Canvas fallback
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx2d.clearRect(0, 0, w, h);
    const light = [0.45, -0.55, 0.70];
    const tris = [];
    cachedParts.forEach((p, pidx) => {
      const verts = p.vertices || p.v;
      const faces = p.indices || p.f;
      const pts = verts.map(v => project2D(v, w, h, cam));
      for (const t of faces) {
        const a = verts[t[0]], b = verts[t[1]], c = verts[t[2]];
        const pa = pts[t[0]], pb = pts[t[1]], pc = pts[t[2]];
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1;
        const ndl = Math.max(0.2, Math.abs((nx * light[0] + ny * light[1] + nz * light[2]) / nl) * 0.8 + 0.2);
        tris.push({ pa, pb, pc, depth: (pa[2] + pb[2] + pc[2]) / 3, col: p.color, ndl, hi: cam.highlightIdx === pidx });
      }
    });
    tris.sort((a, b) => a.depth - b.depth);
    for (const t of tris) {
      ctx2d.beginPath();
      ctx2d.moveTo(t.pa[0], t.pa[1]); ctx2d.lineTo(t.pb[0], t.pb[1]); ctx2d.lineTo(t.pc[0], t.pc[1]);
      ctx2d.closePath();
      if (cam.mode === 'shaded') {
        const r = Math.min(255, Math.round((t.hi ? 78 : t.col[0]) * t.ndl));
        const g = Math.min(255, Math.round((t.hi ? 161 : t.col[1]) * t.ndl));
        const b = Math.min(255, Math.round((t.hi ? 255 : t.col[2]) * t.ndl));
        ctx2d.fillStyle = `rgb(${r},${g},${b})`;
        ctx2d.fill();
      } else {
        ctx2d.strokeStyle = t.hi ? '#4ea1ff' : '#8ec5ff';
        ctx2d.lineWidth = 0.8;
        ctx2d.stroke();
      }
    }
  }

  return { canvas, backend, setScene, render, project2D };
}
"""


def generate_html_preview(report: EvaluationReport, out_html: Path, source_text: str = "") -> Path:
    """Write a self-contained offline WebGL 3D interactive HTML viewer (with 2D fallback) for any evaluated FormaLang model."""
    from . import __version__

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
<title>FormaStudio Preview v{__version__} — {report.fir.model_name}</title>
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
  .toolbar {{ position: absolute; top: 12px; left: 12px; display: flex; gap: 6px; background: rgba(22,28,36,0.9); border: 1px solid var(--border); padding: 6px; border-radius: 8px; z-index: 2; }}
  button {{ background: #212a36; color: var(--text); border: 1px solid #324052; padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: #1c3a5e; border-color: var(--accent); color: #fff; }}
  .hint {{ position: absolute; bottom: 12px; left: 12px; font-size: 11px; color: var(--muted); background: rgba(15,19,24,0.8); padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border); z-index: 2; }}
  pre {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; line-height: 1.45; color: #c9d1d9; white-space: pre-wrap; word-break: break-word; max-height: 360px; overflow: auto; }}
</style>
</head>
<body>
  <aside class="panel">
    <div>
      <h1>FormaStudio Preview</h1>
      <div style="margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span class="badge" id="renderer-badge">WebGL 3D</span>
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
      <button id="btn-side">Side (+X)</button>
    </div>
    <canvas id="cv" role="img" aria-label="Interactive 3D CAD viewport for {report.fir.model_name} (Z-up)"></canvas>
    <div class="hint">Drag: Orbit &nbsp;|&nbsp; Shift+Drag: Pan &nbsp;|&nbsp; Wheel: Zoom &nbsp;|&nbsp; Hardware WebGL Z-up</div>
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
{WEBGL_VIEWPORT_JS}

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

const center = [(bmin[0]+bmax[0])/2, (bmin[1]+bmax[1])/2, (bmin[2]+bmax[2])/2];
const radius = Math.max(1e-4, Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]) * 0.55);

const cam = {{ yaw: -0.68, pitch: 0.48, zoom: 1.0, panX: 0, panY: 0, mode: 'shaded', ortho: false, highlightIdx: -1 }};
const vp = createFormaViewport(document.getElementById('cv'), document.getElementById('renderer-badge'));
const cv = vp.canvas;
vp.setScene(SCENE.parts, center, radius, cam.highlightIdx);

const plist = document.getElementById('part-list');
SCENE.parts.forEach((p, idx) => {{
  const el = document.createElement('div');
  el.className = 'part-item';
  el.innerHTML = `<span class="swatch" style="background:rgb(${{p.color.join(',')}})"></span>
    <span style="flex:1">${{p.name}}</span><span style="color:var(--muted)">${{p.slot}}</span>`;
  el.onclick = () => {{
    cam.highlightIdx = (cam.highlightIdx === idx ? -1 : idx);
    vp.setScene(SCENE.parts, center, radius, cam.highlightIdx);
    vp.render(cam);
  }};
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

let drag = false, lx = 0, ly = 0;
cv.addEventListener('mousedown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = false);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const ddx = e.clientX - lx, ddy = e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  if (e.shiftKey) {{ cam.panX += ddx; cam.panY += ddy; }}
  else {{ cam.yaw += ddx * 0.008; cam.pitch = Math.max(-1.56, Math.min(1.56, cam.pitch + ddy * 0.008)); }}
  vp.render(cam);
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  cam.zoom = Math.max(0.15, Math.min(12, cam.zoom * (e.deltaY > 0 ? 0.9 : 1.11)));
  vp.render(cam);
}}, {{ passive: false }});

document.getElementById('btn-shaded').onclick = e => {{ cam.mode='shaded'; e.target.classList.add('active'); document.getElementById('btn-wire').classList.remove('active'); vp.render(cam); }};
document.getElementById('btn-wire').onclick = e => {{ cam.mode='wire'; e.target.classList.add('active'); document.getElementById('btn-shaded').classList.remove('active'); vp.render(cam); }};
document.getElementById('btn-ortho').onclick = e => {{ cam.ortho = !cam.ortho; e.target.classList.toggle('active', cam.ortho); vp.render(cam); }};
document.getElementById('btn-iso').onclick = () => {{ cam.yaw=-0.68; cam.pitch=0.48; cam.zoom=1; cam.panX=0; cam.panY=0; vp.render(cam); }};
document.getElementById('btn-top').onclick = () => {{ cam.yaw=0; cam.pitch=1.56; vp.render(cam); }};
document.getElementById('btn-front').onclick = () => {{ cam.yaw=0; cam.pitch=0; vp.render(cam); }};
document.getElementById('btn-side').onclick = () => {{ cam.yaw=-Math.PI/2; cam.pitch=0; vp.render(cam); }};
window.addEventListener('resize', () => vp.render(cam));
vp.render(cam);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html

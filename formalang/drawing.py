"""FormaLang v1.2.0 2D Multi-View Orthographic Engineering Drawing Exporter (SVG A3 & AutoCAD R12 DXF)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .bom import generate_bom
from .eval import EvaluationReport
from .geometry import IndexedMesh, collect_meshes

STANDARD_SCALES = [10.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01]


def extract_feature_edges(mesh: IndexedMesh, dihedral_deg: float = 25.0) -> np.ndarray:
    """Return sharp/feature edges of a mesh as an (E, 2, 3) float64 array in millimetres."""
    verts_mm = mesh.vertices.astype(np.float64) * 1000.0
    tris = mesh.indices.astype(np.int64)
    v0 = verts_mm[tris[:, 0]]
    v1 = verts_mm[tris[:, 1]]
    v2 = verts_mm[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    unit_fn = fn / np.maximum(lens, 1e-12)

    cos_thresh = math.cos(math.radians(dihedral_deg))
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi in range(len(tris)):
        a, b, c = int(tris[fi, 0]), int(tris[fi, 1]), int(tris[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(fi)

    segs: List[List[np.ndarray]] = []
    for (u, v), flist in edge_faces.items():
        keep = False
        if len(flist) != 2:
            keep = True
        else:
            dot = float(np.dot(unit_fn[flist[0]], unit_fn[flist[1]]))
            if dot < cos_thresh:
                keep = True
        if keep:
            segs.append([verts_mm[u], verts_mm[v]])

    if not segs:
        return np.zeros((0, 2, 3), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def _collect_all_feature_edges(report: EvaluationReport, dihedral_deg: float = 25.0) -> np.ndarray:
    chunks = [extract_feature_edges(m, dihedral_deg=dihedral_deg) for m in collect_meshes(report.output)]
    chunks = [c for c in chunks if len(c) > 0]
    if not chunks:
        return np.zeros((0, 2, 3), dtype=np.float64)
    return np.vstack(chunks)


def _project_edges(edges_3d: np.ndarray, view: str) -> np.ndarray:
    """Project (E, 2, 3) 3D mm edges into 2D (E, 2, 2) view coordinates (X right, Y up)."""
    x = edges_3d[:, :, 0]
    y = edges_3d[:, :, 1]
    z = edges_3d[:, :, 2]
    if view == "front":      # Looking along +Y: (X, Z)
        u, v = x, z
    elif view == "top":      # Looking along -Z: (X, Y)
        u, v = x, y
    elif view == "right":    # Looking along -X: (Y, Z)
        u, v = y, z
    elif view == "iso":      # Trimetric/isometric projection
        c30 = math.cos(math.radians(30.0))
        s30 = math.sin(math.radians(30.0))
        u = (x - y) * c30
        v = z - (x + y) * s30
    else:
        raise ValueError(f"Unknown view '{view}'")
    return np.stack([u, v], axis=-1)


def _choose_scale(max_w_mm: float, max_h_mm: float, box_w_mm: float, box_h_mm: float) -> float:
    for s in STANDARD_SCALES:
        if max_w_mm * s <= box_w_mm and max_h_mm * s <= box_h_mm:
            return s
    return min(box_w_mm / max(max_w_mm, 1e-6), box_h_mm / max(max_h_mm, 1e-6))


def _format_scale(s: float) -> str:
    if s >= 1.0:
        return f"{int(round(s))}:1" if abs(s - round(s)) < 1e-6 else f"{s:.2f}:1"
    inv = 1.0 / s
    return f"1:{int(round(inv))}" if abs(inv - round(inv)) < 1e-6 else f"1:{inv:.2f}"


def export_drawing_svg(report: EvaluationReport, out_path: Path) -> Path:
    """Export an ISO third-angle A3 (420x297 mm) 4-view engineering drawing SVG with dimensions and title block."""
    edges_3d = _collect_all_feature_edges(report)
    bom = generate_bom(report)
    bmin = np.asarray(report.bounds_min, dtype=np.float64) * 1000.0
    bmax = np.asarray(report.bounds_max, dtype=np.float64) * 1000.0
    dx, dy, dz = (bmax - bmin).tolist()

    # A3 landscape sheet: 420 x 297 mm
    W, H = 420.0, 297.0
    # 4 viewports inside drawing frame (15..405 x 15..245, title block in bottom-right)
    view_boxes = {
        "top":   (25.0,  22.0, 170.0, 102.0, "TOP VIEW (+Z)"),
        "front": (25.0, 140.0, 170.0, 102.0, "FRONT VIEW (-Y)"),
        "right": (215.0, 140.0, 170.0, 102.0, "RIGHT VIEW (+X)"),
        "iso":   (215.0,  22.0, 170.0, 102.0, "ISOMETRIC"),
    }

    projected = {k: _project_edges(edges_3d, k) for k in view_boxes}
    max_span_u = max(
        (float(p[:, :, 0].max() - p[:, :, 0].min()) if len(p) else 1.0)
        for p in projected.values()
    )
    max_span_v = max(
        (float(p[:, :, 1].max() - p[:, :, 1].min()) if len(p) else 1.0)
        for p in projected.values()
    )
    scale = _choose_scale(max_span_u, max_span_v, 138.0, 74.0)

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">',
        '<defs><style>'
        'text{font-family:monospace,sans-serif;fill:#0f172a;}'
        '.frame{fill:#ffffff;stroke:#0f172a;stroke-width:0.6;}'
        '.inner{fill:none;stroke:#0f172a;stroke-width:0.35;}'
        '.edge{stroke:#0f172a;stroke-width:0.32;stroke-linecap:round;fill:none;}'
        '.dim{stroke:#0369a1;stroke-width:0.22;fill:none;}'
        '.dim-txt{font-size:3.2px;fill:#0369a1;text-anchor:middle;}'
        '.lbl{font-size:3.6px;font-weight:700;fill:#334155;}'
        '.tb-lbl{font-size:2.8px;fill:#475569;}'
        '.tb-val{font-size:3.8px;font-weight:700;fill:#0f172a;}'
        '</style></defs>',
        f'<rect class="frame" x="0" y="0" width="{W}" height="{H}"/>',
        f'<rect class="inner" x="10" y="10" width="{W - 20}" height="{H - 20}"/>',
    ]

    for vname, (bx, by, bw, bh, title) in view_boxes.items():
        pts = projected[vname]
        svg.append(f'<g id="view-{vname}">')
        svg.append(f'<text class="lbl" x="{bx:.2f}" y="{by + 4.0:.2f}">{title}</text>')
        if len(pts) > 0:
            umin, umax = float(pts[:, :, 0].min()), float(pts[:, :, 0].max())
            vmin, vmax = float(pts[:, :, 1].min()), float(pts[:, :, 1].max())
            uc = 0.5 * (umin + umax)
            vc = 0.5 * (vmin + vmax)
            cx = bx + bw * 0.5
            cy = by + bh * 0.5 + 3.0

            # Build single compact SVG path for all feature edges in this view
            d_parts: List[str] = []
            for e in pts:
                x0 = cx + (float(e[0, 0]) - uc) * scale
                y0 = cy - (float(e[0, 1]) - vc) * scale
                x1 = cx + (float(e[1, 0]) - uc) * scale
                y1 = cy - (float(e[1, 1]) - vc) * scale
                if math.hypot(x1 - x0, y1 - y0) > 0.05:
                    d_parts.append(f"M{x0:.2f},{y0:.2f}L{x1:.2f},{y1:.2f}")
            svg.append(f'<path class="edge" d="{"".join(d_parts)}"/>')

            # Overall dimension callouts on orthographic views
            if vname in ("top", "front", "right"):
                x_left = cx + (umin - uc) * scale
                x_right = cx + (umax - uc) * scale
                y_bot = cy - (vmin - vc) * scale
                y_top = cy - (vmax - vc) * scale
                dim_u = dx if vname in ("top", "front") else dy
                dim_v = dy if vname == "top" else dz
                # Horizontal dimension below view
                yd = y_bot + 7.0
                svg.append(
                    f'<path class="dim" d="M{x_left:.2f},{y_bot + 1:.2f}L{x_left:.2f},{yd + 1.5:.2f}'
                    f'M{x_right:.2f},{y_bot + 1:.2f}L{x_right:.2f},{yd + 1.5:.2f}'
                    f'M{x_left:.2f},{yd:.2f}L{x_right:.2f},{yd:.2f}"/>'
                )
                svg.append(f'<text class="dim-txt" x="{0.5*(x_left+x_right):.2f}" y="{yd - 1.2:.2f}">{dim_u:.2f} mm</text>')
                # Vertical dimension right of view
                xd = x_right + 8.0
                svg.append(
                    f'<path class="dim" d="M{x_right + 1:.2f},{y_top:.2f}L{xd + 1.5:.2f},{y_top:.2f}'
                    f'M{x_right + 1:.2f},{y_bot:.2f}L{xd + 1.5:.2f},{y_bot:.2f}'
                    f'M{xd:.2f},{y_top:.2f}L{xd:.2f},{y_bot:.2f}"/>'
                )
                ym = 0.5 * (y_top + y_bot)
                svg.append(
                    f'<text class="dim-txt" transform="translate({xd + 3.2:.2f},{ym:.2f}) rotate(-90)">{dim_v:.2f} mm</text>'
                )
        svg.append("</g>")

    # ISO-style Title Block (bottom-right: 250..410 x 252..287)
    tx, ty, tw, th = 240.0, 252.0, 170.0, 35.0
    svg.append(f'<g id="title-block">')
    svg.append(f'<rect class="inner" x="{tx}" y="{ty}" width="{tw}" height="{th}"/>')
    svg.append(f'<line class="inner" x1="{tx}" y1="{ty + 12}" x2="{tx + tw}" y2="{ty + 12}"/>')
    svg.append(f'<line class="inner" x1="{tx}" y1="{ty + 24}" x2="{tx + tw}" y2="{ty + 24}"/>')
    svg.append(f'<line class="inner" x1="{tx + 85}" y1="{ty + 12}" x2="{tx + 85}" y2="{ty + th}"/>')
    svg.append(f'<text class="tb-lbl" x="{tx + 3}" y="{ty + 4}">MODEL</text>')
    svg.append(f'<text class="tb-val" x="{tx + 3}" y="{ty + 9.5}">{report.fir.model_name}</text>')
    svg.append(f'<text class="tb-lbl" x="{tx + 3}" y="{ty + 16}">DIMS (X x Y x Z mm)</text>')
    svg.append(f'<text class="tb-val" x="{tx + 3}" y="{ty + 21.5}">{dx:.1f} x {dy:.1f} x {dz:.1f}</text>')
    svg.append(f'<text class="tb-lbl" x="{tx + 88}" y="{ty + 16}">SCALE / UNITS</text>')
    svg.append(f'<text class="tb-val" x="{tx + 88}" y="{ty + 21.5}">{_format_scale(scale)}  |  SI mm (ISO 3rd Angle)</text>')
    svg.append(f'<text class="tb-lbl" x="{tx + 3}" y="{ty + 28}">MASS / PARTS</text>')
    svg.append(f'<text class="tb-val" x="{tx + 3}" y="{ty + 33}">{bom["totals"]["mass_g"]:.2f} g  ({bom["part_count"]} parts)</text>')
    svg.append(f'<text class="tb-lbl" x="{tx + 88}" y="{ty + 28}">FIR GRAPH HASH</text>')
    svg.append(f'<text class="tb-val" x="{tx + 88}" y="{ty + 33}">{report.fir.graph_hash[:16]}</text>')
    svg.append("</g>")
    svg.append("</svg>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg), encoding="utf-8")
    return out_path


def export_drawing_dxf(report: EvaluationReport, out_path: Path) -> Path:
    """Export 1:1 SI millimetre 2D orthographic feature edges (FRONT, TOP, RIGHT) as AutoCAD R12 ASCII DXF."""
    edges_3d = _collect_all_feature_edges(report)
    bmin = np.asarray(report.bounds_min, dtype=np.float64) * 1000.0
    bmax = np.asarray(report.bounds_max, dtype=np.float64) * 1000.0
    dx, dy, dz = (bmax - bmin).tolist()
    gap = max(20.0, 0.25 * max(dx, dy, dz))

    # Place Front at (0, 0), Top above Front (+dz + gap), Right to right of Front (+dx + gap)
    offsets = {
        "FRONT": (0.0, 0.0),
        "TOP":   (0.0, dz + gap),
        "RIGHT": (dx + gap, 0.0),
    }

    lines: List[str] = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$INSUNITS",
        "70", "4",  # 4 = Millimetres
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    for layer, (ox, oy) in offsets.items():
        pts = _project_edges(edges_3d, layer.lower())
        if len(pts) == 0:
            continue
        umin = float(pts[:, :, 0].min())
        vmin = float(pts[:, :, 1].min())
        for e in pts:
            x0 = float(e[0, 0]) - umin + ox
            y0 = float(e[0, 1]) - vmin + oy
            x1 = float(e[1, 0]) - umin + ox
            y1 = float(e[1, 1]) - vmin + oy
            if math.hypot(x1 - x0, y1 - y0) <= 1e-6:
                continue
            lines.extend([
                "0", "LINE",
                "8", layer,
                "10", f"{x0:.6f}",
                "20", f"{y0:.6f}",
                "30", "0.0",
                "11", f"{x1:.6f}",
                "21", f"{y1:.6f}",
                "31", "0.0",
            ])

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def validate_dxf(dxf_path: Path) -> Dict[str, Any]:
    """Independently validate an AutoCAD R12 ASCII DXF file structure, layers, and LINE entities."""
    raw = [l.strip() for l in dxf_path.read_text(encoding="utf-8").splitlines()]
    errors: List[str] = []
    if len(raw) % 2 != 0:
        errors.append("Odd number of DXF group-code/value lines")
    if "ENTITIES" not in raw or not raw or raw[-1] != "EOF":
        errors.append("Missing ENTITIES section or EOF marker")

    line_count = 0
    layers: set[str] = set()
    for i in range(0, len(raw) - 1, 2):
        code, val = raw[i], raw[i + 1]
        if code == "0" and val == "LINE":
            line_count += 1
        elif code == "8":
            layers.add(val)

    if line_count < 1:
        errors.append("DXF contains zero LINE entities")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "file_bytes": dxf_path.stat().st_size,
        "line_count": line_count,
        "layers": sorted(layers),
    }

#!/usr/bin/env python3
"""
Generates crisp, publication-grade IEEE vector SVG figures directly from
`benchmarks/ferricage_eval_results.csv` and `benchmarks/wireless_kpis.csv`.
Zero external dependencies (pure Python standard library).
"""

import csv
import math
from pathlib import Path
from typing import Dict, List


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def svg_header(w: int, h: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'<title>{title}</title>\n'
        f'<rect width="100%" height="100%" fill="#ffffff"/>\n'
        f'<style>'
        f'text {{ font-family: "Liberation Sans", Arial, Helvetica, sans-serif; fill: #1e293b; }}'
        f'.title {{ font-size: 15px; font-weight: 700; }}'
        f'.axis {{ font-size: 11px; fill: #475569; }}'
        f'.val {{ font-size: 9.5px; font-weight: 600; fill: #0f172a; }}'
        f'.leg {{ font-size: 11px; }}'
        f'</style>\n'
    )


def gen_fig1_latency(by_name: Dict[str, Dict[str, str]], out_path: Path) -> None:
    w, h = 760, 380
    ml, mr, mt, mb = 70, 30, 52, 85
    pw, ph = w - ml - mr, h - mt - mb

    items = [
        ("Native Rust\n(Unsafe)", "native_rust_inproc"),
        ("Ferricage AOT\n(Fuel-Metered)", "ferricage_aot_100k_tti"),
        ("Ferricage AOT\n(Epoch-Only)", "ferricage_aot_epoch_only_100k"),
        ("Python Local\nIPC (Pipe)", "python_local_ipc"),
        ("O-RAN xApp\n(TCP/JSON)", "oran_xapp_tcp_rpc"),
        ("Docker xApp\n(Container)", "docker_container_xapp"),
    ]
    items = [(lbl, by_name[k]) for lbl, k in items if k in by_name]

    y_min_log, y_max_log = -1.0, 3.35  # 0.1 us to ~2200 us

    def y_pos(val_us: float) -> float:
        lv = math.log10(max(val_us, 0.1))
        frac = (lv - y_min_log) / (y_max_log - y_min_log)
        return mt + ph * (1.0 - max(0.0, min(1.0, frac)))

    out = [svg_header(w, h, "Fig 1: Control-Loop Tail Latency Comparison")]
    out.append(f'<text x="{w/2}" y="26" text-anchor="middle" class="title">Control-Loop Latency Distribution Across Baselines (Log Scale, µs)</text>')

    # Horizontal grid lines (0.1, 1, 10, 100, 1000 us)
    for exp, lbl in [(-1, "0.1"), (0, "1"), (1, "10"), (2, "100"), (3, "1000")]:
        y = y_pos(10 ** exp)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{lbl}</text>')

    # 200 us dApp deadline line
    y_dl = y_pos(200.0)
    out.append(f'<line x1="{ml}" y1="{y_dl:.1f}" x2="{w-mr}" y2="{y_dl:.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>')
    out.append(f'<text x="{w-mr-4}" y="{y_dl-5:.1f}" text-anchor="end" style="font-size:10px;font-weight:700;fill:#dc2626;">200 µs dApp Deadline</text>')

    # Axes
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2})" class="axis">Latency (µs, log scale)</text>')

    colors = [("p50_us", "P50", "#0284c7"), ("p99_us", "P99", "#0f766e"), ("p999_us", "P99.9", "#d97706")]
    group_w = pw / len(items)
    bar_w = min(26.0, (group_w - 28) / 3.0)

    for idx, (lbl, row) in enumerate(items):
        gx = ml + idx * group_w + group_w / 2.0
        for b_i, (col, _cname, color) in enumerate(colors):
            val = float(row[col])
            bx = gx + (b_i - 1.5) * (bar_w + 3)
            by = y_pos(val)
            bh = (mt + ph) - by
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            txt = f"{val:.2f}" if val < 10 else f"{val:.0f}"
            out.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{txt}</text>')
        for li, line in enumerate(lbl.split("\n")):
            out.append(f'<text x="{gx:.1f}" y="{mt+ph+18+li*14:.1f}" text-anchor="middle" class="axis">{line}</text>')

    # Legend
    lx = ml + 10
    ly = h - 22
    for i, (_col, cname, color) in enumerate(colors):
        x0 = lx + i * 90
        out.append(f'<rect x="{x0}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        out.append(f'<text x="{x0+17}" y="{ly}" class="leg">{cname}</text>')

    out.append("</svg>")
    out_path.write_text("\n".join(out), encoding="utf-8")


def gen_fig2_scaling(by_name: Dict[str, Dict[str, str]], out_path: Path) -> None:
    w, h = 720, 340
    ml, mr, mt, mb = 68, 70, 50, 62
    pw, ph = w - ml - mr, h - mt - mb

    pts = [
        (1, "ferricage_aot_1ue"),
        (10, "ferricage_aot_10ue"),
        (50, "ferricage_aot_50ue"),
        (100, "ferricage_aot_100ue"),
    ]
    pts = [(u, by_name[k]) for u, k in pts if k in by_name]

    out = [svg_header(w, h, "Fig 2: Multi-Tenant Scaling (1-100 UEs)")]
    out.append(f'<text x="{w/2}" y="26" text-anchor="middle" class="title">Ferricage Multi-Tenant Scaling: Latency &amp; Memory Footprint (1–100 Concurrent UEs)</text>')

    # Left Y: Latency 0..30 us; Right Y: Memory 0..15 MiB
    max_lat = 30.0
    max_mem_mib = 15.0

    for yv in [0, 5, 10, 15, 20, 25, 30]:
        y = mt + ph * (1.0 - yv / max_lat)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}</text>')
    for mv in [0, 5, 10, 15]:
        y = mt + ph * (1.0 - mv / max_mem_mib)
        out.append(f'<text x="{w-mr+8}" y="{y+4:.1f}" text-anchor="start" style="font-size:11px;fill:#7c3aed;">{mv} MiB</text>')

    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{w-mr}" y1="{mt}" x2="{w-mr}" y2="{mt+ph}" stroke="#7c3aed" stroke-width="1.2"/>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2})" class="axis">Inference Latency (µs)</text>')
    out.append(f'<text x="{w-14}" y="{mt+ph/2}" text-anchor="middle" transform="rotate(90 {w-14} {mt+ph/2})" style="font-size:11px;fill:#7c3aed;">Total Linear Memory (MiB)</text>')

    xs = [ml + (i + 0.5) * (pw / len(pts)) for i in range(len(pts))]

    # Memory bars (right axis)
    for (u, row), x in zip(pts, xs):
        mem_mib = float(row["linear_mem_kib"]) / 1024.0
        by = mt + ph * (1.0 - min(mem_mib / max_mem_mib, 1.0))
        bh = (mt + ph) - by
        out.append(f'<rect x="{x-22:.1f}" y="{by:.1f}" width="44" height="{bh:.1f}" fill="#ede9fe" stroke="#7c3aed" stroke-width="1" rx="2"/>')
        out.append(f'<text x="{x:.1f}" y="{mt+ph+18:.1f}" text-anchor="middle" class="axis">{u} UEs</text>')

    # Latency polylines (P50, P99, P99.9)
    for col, lbl, color in [("p50_us", "P50", "#0284c7"), ("p99_us", "P99", "#0f766e"), ("p999_us", "P99.9", "#d97706")]:
        coords = []
        for (_u, row), x in zip(pts, xs):
            val = float(row[col])
            y = mt + ph * (1.0 - min(val / max_lat, 1.0))
            coords.append((x, y, val))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for x, y, val in coords:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            out.append(f'<text x="{x:.1f}" y="{y-7:.1f}" text-anchor="middle" class="val">{val:.2f}</text>')

    # Legend
    ly = h - 16
    for i, (lbl, color) in enumerate([("P50 Latency", "#0284c7"), ("P99 Latency", "#0f766e"), ("P99.9 Latency", "#d97706"), ("Linear Memory (128 KiB/UE)", "#7c3aed")]):
        x0 = ml + i * 145
        out.append(f'<rect x="{x0}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        out.append(f'<text x="{x0+16}" y="{ly}" class="leg">{lbl}</text>')

    out.append("</svg>")
    out_path.write_text("\n".join(out), encoding="utf-8")


def gen_fig3_wireless(kpi_rows: List[Dict[str, str]], out_path: Path) -> None:
    w, h = 680, 320
    ml, mr, mt, mb = 64, 64, 50, 62
    pw, ph = w - ml - mr, h - mt - mb

    out = [svg_header(w, h, "Fig 3: Wireless Link-Adaptation KPIs")]
    out.append(f'<text x="{w/2}" y="26" text-anchor="middle" class="title">Wireless KPI Parity on 80,000 3GPP CDL-C UE-Slots (Goodput &amp; BLER)</text>')

    max_gp = 3.0
    max_bler = 12.0  # percent

    for v in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        y = mt + ph * (1.0 - v / max_gp)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{v:.1f}</text>')
    for b in [0, 3, 6, 9, 12]:
        y = mt + ph * (1.0 - b / max_bler)
        out.append(f'<text x="{w-mr+8}" y="{y+4:.1f}" text-anchor="start" style="font-size:11px;fill:#dc2626;">{b}%</text>')

    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{w-mr}" y1="{mt}" x2="{w-mr}" y2="{mt+ph}" stroke="#dc2626" stroke-width="1.2"/>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2})" class="axis">Effective Goodput (bps/Hz)</text>')
    out.append(f'<text x="{w-14}" y="{mt+ph/2}" text-anchor="middle" transform="rotate(90 {w-14} {mt+ph/2})" style="font-size:11px;fill:#dc2626;">Average BLER (%)</text>')

    group_w = pw / len(kpi_rows)
    for i, row in enumerate(kpi_rows):
        cx = ml + (i + 0.5) * group_w
        gp = float(row["effective_goodput_bps_hz"])
        bler_pct = float(row["avg_bler"]) * 100.0

        gy = mt + ph * (1.0 - gp / max_gp)
        by = mt + ph * (1.0 - bler_pct / max_bler)
        out.append(f'<rect x="{cx-36:.1f}" y="{gy:.1f}" width="32" height="{(mt+ph)-gy:.1f}" fill="#0284c7" rx="2"/>')
        out.append(f'<text x="{cx-20:.1f}" y="{gy-5:.1f}" text-anchor="middle" class="val">{gp:.3f}</text>')

        out.append(f'<rect x="{cx+4:.1f}" y="{by:.1f}" width="32" height="{(mt+ph)-by:.1f}" fill="#f87171" rx="2"/>')
        out.append(f'<text x="{cx+20:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{bler_pct:.2f}%</text>')

        label = row["policy"].replace("_", " ")
        out.append(f'<text x="{cx:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" class="axis">{label}</text>')

    ly = h - 16
    out.append(f'<rect x="{ml}" y="{ly-10}" width="12" height="12" fill="#0284c7" rx="2"/>')
    out.append(f'<text x="{ml+17}" y="{ly}" class="leg">Effective Goodput (bps/Hz, higher is better)</text>')
    out.append(f'<rect x="{ml+290}" y="{ly-10}" width="12" height="12" fill="#f87171" rx="2"/>')
    out.append(f'<text x="{ml+307}" y="{ly}" class="leg">Average BLER (%, lower is better)</text>')

    out.append("</svg>")
    out_path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    eval_rows = load_csv(Path("benchmarks/ferricage_eval_results.csv"))
    kpi_rows = load_csv(Path("benchmarks/wireless_kpis.csv"))
    by_name = {r["scenario"]: r for r in eval_rows}

    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen_fig1_latency(by_name, fig_dir / "fig1_latency_comparison.svg")
    gen_fig2_scaling(by_name, fig_dir / "fig2_multi_ue_scaling.svg")
    gen_fig3_wireless(kpi_rows, fig_dir / "fig3_wireless_kpis.svg")
    print(f"[figures] Generated 3 publication SVG figures in {fig_dir}/")


if __name__ == "__main__":
    main()

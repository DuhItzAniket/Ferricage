#!/usr/bin/env python3
"""
Generates `paper/figures/fig4_fault_isolation_timeline.svg` showing per-TTI latency
for a healthy co-located neighbor UE (#1) vs. a rogue UE (#0) experiencing
InfiniteLoop, OutOfBoundsPanic, and MemoryExhaustion faults inside QuellDU.
"""

import csv
from pathlib import Path


def main() -> None:
    in_csv = Path("benchmarks/earlier/fault_isolation_timeline.csv")
    out_svg = Path("paper/figures/fig4_fault_isolation_timeline.svg")

    rows = list(csv.DictReader(in_csv.open("r", encoding="utf-8")))
    ue0 = [r for r in rows if int(r["ue_id"]) == 0]
    ue1 = [r for r in rows if int(r["ue_id"]) == 1]

    w, h = 760, 340
    ml, mr, mt, mb = 68, 30, 50, 62
    pw, ph = w - ml - mr, h - mt - mb

    slots = sorted({int(r["slot_id"]) for r in rows})
    s_min, s_max = slots[0], slots[-1]
    max_y = 120.0  # microseconds

    def x_pos(s: int) -> float:
        return ml + pw * (s - s_min) / max(s_max - s_min, 1)

    def y_pos(us: float) -> float:
        return mt + ph * (1.0 - min(us, max_y) / max_y)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<title>Fig 4: Multi-Tenant Fault-Isolation Timeline</title>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: "Liberation Sans", Arial, Helvetica, sans-serif; fill: #1e293b; }'
        '.title { font-size: 14.5px; font-weight: 700; }'
        '.axis { font-size: 11px; fill: #475569; }'
        '.ann { font-size: 10px; font-weight: 700; fill: #b91c1c; }'
        '.leg { font-size: 11px; }'
        '</style>',
        f'<text x="{w/2}" y="26" text-anchor="middle" class="title">Noisy-Neighbor Fault Isolation: Co-Located Neighbor UE #1 vs. Rogue UE #0</text>',
    ]

    for yv in [0, 20, 40, 60, 80, 100, 120]:
        y = y_pos(yv)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}</text>')

    step = max(1, (s_max - s_min) // 6)
    for sv in range(s_min, s_max + 1, step):
        x = x_pos(sv)
        out.append(f'<text x="{x:.1f}" y="{mt+ph+18:.1f}" text-anchor="middle" class="axis">TTI {sv}</text>')

    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2})" class="axis">Per-TTI Latency / Recovery (µs)</text>')

    # Plot Neighbor UE #1 (healthy) polyline
    pts_ue1 = " ".join(f"{x_pos(int(r['slot_id'])):.1f},{y_pos(float(r['latency_us'])):.1f}" for r in ue1)
    out.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2" points="{pts_ue1}"/>')

    # Plot Rogue UE #0 total time (latency + recovery) and annotate fault events
    trap_names = {1: "OutOfFuel (InfLoop)", 2: "OOB Memory Trap", 3: "MemCap Unreachable"}
    pts_ue0 = []
    for r in ue0:
        s = int(r["slot_id"])
        lat = float(r["latency_us"])
        rec = float(r["recovery_us"])
        total = lat + rec
        pts_ue0.append(f"{x_pos(s):.1f},{y_pos(total):.1f}")
        if r["trapped"] == "1":
            tk = int(r["trap_kind"])
            x = x_pos(s)
            y = y_pos(total)
            out.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#fecaca" stroke-width="1.2" stroke-dasharray="4,3"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#dc2626"/>')
            out.append(f'<text x="{x:.1f}" y="{max(mt+12, y-8):.1f}" text-anchor="middle" class="ann">{trap_names.get(tk, "Trap")} ({total:.0f} µs)</text>')

    out.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="1.4" opacity="0.85" points="{" ".join(pts_ue0)}"/>')

    ly = h - 16
    out.append(f'<rect x="{ml}" y="{ly-10}" width="12" height="12" fill="#0284c7" rx="2"/>')
    out.append(f'<text x="{ml+17}" y="{ly}" class="leg">Healthy Neighbor UE #1 (undisturbed ~0.8 µs, 0 drops)</text>')
    out.append(f'<rect x="{ml+340}" y="{ly-10}" width="12" height="12" fill="#dc2626" rx="2"/>')
    out.append(f'<text x="{ml+357}" y="{ly}" class="leg">Rogue UE #0 (trapped + isolated recovery)</text>')
    out.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(out), encoding="utf-8")
    print(f"[figures] Generated noisy-neighbor fault-isolation timeline -> {out_svg}")


if __name__ == "__main__":
    main()

"""Generate a self-contained zero-CDN HTML visual summary from M3D-17 summary.json."""

import argparse
from html import escape
import json

from .adapter import RESULTS, require


def build_html(summary):
    cls = summary["classes"]
    sc = summary["scores"]
    dec = summary["decisions"]

    gate_a_arms = [
        ("live_2d", "2D Baseline"),
        ("schur_safe_sham", "Schur Safe Sham Placebo"),
        ("schur_safe_graph", "Schur Safe 2D Graph"),
        ("schur_safe_3d", "Schur Safe 3D (Primary)"),
        ("schur_legacy_graph", "Schur Legacy 2D Graph"),
        ("schur_legacy_3d", "Schur Legacy 3D"),
        ("schur_linear_graph", "Schur Linear 2D Graph"),
        ("schur_linear_3d", "Schur Linear 3D"),
        ("schur_d1_3d", "Schur D1 Density 3D"),
        ("schur_d2_3d", "Schur D2 Charge 3D"),
    ]
    gate_b_arms = [
        ("live_2d", "2D Baseline"),
        ("schur_safe_3d", "Schur Safe 3D (Uniform W=J)"),
        ("schur_coh_static_3d", "Schur Static Coherence (G=I)"),
        ("schur_coh_frozen_3d", "Schur Frozen 3D (dK/dt=0)"),
        ("schur_coh_gain_3d", "Schur Gain-Matched 3D"),
        ("schur_coh_mean_3d", "Schur Consensus-Matched 3D"),
        ("schur_coh_frozrank_3d", "Schur Frozen-Rank 3D"),
        ("schur_coh_live_graph", "Schur Living Coherence 2D Graph"),
        ("schur_coh_live_3d", "Schur Living Coherence 3D (Primary)"),
        ("schur_yukawa_live_3d", "Schur Yukawa Live 3D (Probe)"),
    ]

    def bars_svg(title, items, values, unit_suffix, color, baseline_val):
        w, bar_h, pad_l, pad_r, pad_t = 580, 22, 225, 60, 32
        h = pad_t + len(items) * (bar_h + 6) + 20
        vmin = min(values) * 0.92
        vmax = max(values) * 1.04
        span = max(vmax - vmin, 1e-6)
        plot_w = w - pad_l - pad_r
        bx = pad_l + (baseline_val - vmin) / span * plot_w
        rows = [f'<text x="12" y="20" font-size="13" font-weight="600" fill="#1e293b">{escape(title)}</text>']
        rows.append(f'<line x1="{bx:.1f}" y1="{pad_t - 6}" x2="{bx:.1f}" y2="{h - 10}" stroke="#94a3b8" stroke-dasharray="4 3"/>')
        for idx, ((_, label), val) in enumerate(zip(items, values)):
            y = pad_t + idx * (bar_h + 6)
            bw = max(2.0, (val - vmin) / span * plot_w)
            fill = "#0f766e" if "(Primary)" in label else color
            rows.append(f'<text x="{pad_l - 8}" y="{y + 15}" text-anchor="end" font-size="11" fill="#334155">{escape(label)}</text>')
            rows.append(f'<rect x="{pad_l}" y="{y + 2}" width="{bw:.1f}" height="{bar_h - 4}" rx="3" fill="{fill}"/>')
            rows.append(f'<text x="{pad_l + bw + 6:.1f}" y="{y + 15}" font-size="11" fill="#0f172a">{val:.2f}{unit_suffix}</text>')
        return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(rows)}</svg>'

    a_r768 = [100.0 * cls[k]["available"] for k, _ in gate_a_arms]
    a_q10 = [100.0 * sc[k]["qwen"]["top10"] for k, _ in gate_a_arms]
    b_r768 = [100.0 * cls[k]["available"] for k, _ in gate_b_arms]
    b_q10 = [100.0 * sc[k]["qwen"]["top10"] for k, _ in gate_b_arms]

    dec_rows = []
    for k in ("A1", "A2", "B1", "B2"):
        d = dec[k]
        badge = "#047857" if d["verdict"] == "PASS" else "#64748b"
        dec_rows.append(
            f"<tr><td><strong>{k}</strong></td><td>{escape(d['primary'])}</td>"
            f"<td>{escape(d['endpoint'])}</td><td>{100*d['min_delta']:+.2f} pp</td>"
            f"<td>{d['p_raw']:.4f}</td><td>{d['p_holm4']:.4f}</td>"
            f"<td style='color:{badge};font-weight:700'>{escape(d['verdict'])}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>M3D-17 Schur Spatial Specificity &amp; Living Coherence</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:24px;background:#f8fafc;color:#0f172a}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(580px,1fr));gap:18px;margin-top:16px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:7px 10px;text-align:left}}
th{{background:#f1f5f9;color:#334155}}
h1{{margin:0 0 6px 0;font-size:20px}}
.sub{{color:#475569;font-size:13px;margin-bottom:14px}}
</style></head><body>
<h1>M3D-17 · Schur Spatial Specificity &amp; Distance-Preserving Living Coherence</h1>
<div class="sub">1,011 FDA drugs · 5 multi-ring-scaffold- &amp; cluster-disjoint folds × 3 draws · 469 intact groups · PRELIMINARY / EXPLORATORY</div>
<div class="card">
<table><thead><tr><th>Gate</th><th>Primary Arm</th><th>Endpoint</th><th>Min Δ vs Mandatory Controls</th><th>Raw p</th><th>Holm-4 p</th><th>Verdict</th></tr></thead>
<tbody>{"".join(dec_rows)}</tbody></table>
</div>
<div class="grid">
<div class="card">{bars_svg("Gate A · 27-Class Macro Recall (768 labels, %)", gate_a_arms, a_r768, "%", "#2563eb", a_r768[0])}</div>
<div class="card">{bars_svg("Gate A · Qwen2.5-1.5B L14 Top-10 Retrieval (%)", gate_a_arms, a_q10, "%", "#7c3aed", a_q10[0])}</div>
<div class="card">{bars_svg("Gate B · 27-Class Macro Recall (768 labels, %)", gate_b_arms, b_r768, "%", "#2563eb", b_r768[0])}</div>
<div class="card">{bars_svg("Gate B · Qwen2.5-1.5B L14 Top-10 Retrieval (%)", gate_b_arms, b_q10, "%", "#7c3aed", b_q10[0])}</div>
</div>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="schur3d01")
    args = parser.parse_args()
    require(args.name.isidentifier(), "Use a simple directory name")
    folder = RESULTS / args.name
    summary = json.loads((folder / "summary.json").read_bytes())
    html = build_html(summary)
    out = folder / "comparison.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

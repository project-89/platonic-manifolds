"""Generate a self-contained zero-CDN HTML visual summary from M3D-18 summary.json."""

import argparse
from html import escape
import json

from .adapter import RESULTS, require


def build_html(summary):
    cls = summary["classes"]
    sc = summary["scores"]
    dec = summary["decisions"]

    q_arms = [
        ("live_2d", "2D Baseline (live_2d)"),
        ("autonomous", "Autonomous (beta=0, K live)"),
        ("q_recip_sham", "Env Q Sham (Deranged)"),
        ("q_oneway_clamped", "Env Q One-Way Clamped"),
        ("q_oneway_evolving", "Env Q One-Way Evolving"),
        ("q_recip_frozen_k", "Env Q Frozen K (dK/dt=0)"),
        ("q_recip_gain_k", "Env Q Gain-Matched K"),
        ("q_recip_rank0_k", "Env Q Initial-Rank K"),
        ("q_recip_frozrank_k", "Env Q Shadow Frozen-Rank K"),
        ("q_static_env_smooth", "Env Q Static Env Smooth"),
        ("q_static_env_ridge_g1", "Env Q Static Env Ridge (g=1)"),
        ("static_kridge_full_g1", "Static Full E7c KRidge (g=1)"),
        ("q_recip_live", "Env Q Reciprocal Live (Primary)"),
    ]
    p_arms = [
        ("live_2d", "2D Baseline (live_2d)"),
        ("autonomous", "Autonomous (beta=0, K live)"),
        ("p_recip_sham", "Env P Sham (Deranged)"),
        ("p_oneway_clamped", "Env P One-Way Clamped"),
        ("p_oneway_evolving", "Env P One-Way Evolving"),
        ("p_recip_frozen_k", "Env P Frozen K (dK/dt=0)"),
        ("p_recip_gain_k", "Env P Gain-Matched K"),
        ("p_recip_rank0_k", "Env P Initial-Rank K"),
        ("p_recip_frozrank_k", "Env P Shadow Frozen-Rank K"),
        ("p_static_env_smooth", "Env P Static Env Smooth"),
        ("p_static_env_ridge_g1", "Env P Static Env Ridge (g=1)"),
        ("static_kridge_full_g1", "Static Full E7c KRidge (g=1)"),
        ("p_recip_live", "Env P Reciprocal Live (Primary)"),
    ]

    def bars_svg(title, items, values, unit_suffix, color, baseline_val):
        w, bar_h, pad_l, pad_r, pad_t = 600, 20, 225, 62, 32
        h = pad_t + len(items) * (bar_h + 5) + 18
        vmin = min(values) * 0.92
        vmax = max(values) * 1.04
        span = max(vmax - vmin, 1e-6)
        plot_w = w - pad_l - pad_r
        bx = pad_l + (baseline_val - vmin) / span * plot_w
        rows = [f'<text x="12" y="20" font-size="13" font-weight="600" fill="#1e293b">{escape(title)}</text>']
        rows.append(f'<line x1="{bx:.1f}" y1="{pad_t - 6}" x2="{bx:.1f}" y2="{h - 10}" stroke="#94a3b8" stroke-dasharray="4 3"/>')
        for idx, ((_, label), val) in enumerate(zip(items, values)):
            y = pad_t + idx * (bar_h + 5)
            bw = max(2.0, (val - vmin) / span * plot_w)
            fill = "#0f766e" if "(Primary)" in label else color
            rows.append(f'<text x="{pad_l - 8}" y="{y + 14}" text-anchor="end" font-size="11" fill="#334155">{escape(label)}</text>')
            rows.append(f'<rect x="{pad_l}" y="{y + 2}" width="{bw:.1f}" height="{bar_h - 4}" rx="3" fill="{fill}"/>')
            rows.append(f'<text x="{pad_l + bw + 6:.1f}" y="{y + 14}" font-size="11" fill="#0f172a">{val:.2f}{unit_suffix}</text>')
        return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(rows)}</svg>'

    a1_vals = [100.0 * cls[k]["available"] for k, _ in q_arms]
    a2_vals = [100.0 * sc[k]["zeronn"]["top10"] for k, _ in q_arms]
    b1_vals = [100.0 * sc[k]["qwen"]["top10"] for k, _ in p_arms]
    b2_vals = [100.0 * sc[k]["zeronn"]["top10"] for k, _ in p_arms]

    dec_rows = []
    for k in ("A1", "A2", "B1", "B2"):
        d = dec[k]
        badge = "#047857" if d["verdict"] == "PASS" else "#64748b"
        dec_rows.append(
            f"<tr><td><strong>{k}</strong></td><td>{escape(d['primary'])}</td>"
            f"<td>{escape(d['endpoint'])}</td><td>{100*d['min_delta']:+.2f} pp</td>"
            f"<td>{escape(d['worst_delta_comp'])}</td><td>{d['p_raw']:.4f}</td>"
            f"<td>{d['p_holm4']:.4f}</td><td style='color:{badge};font-weight:700'>{escape(d['verdict'])}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>M3D-18 Reciprocal Cross-Modal Living Lattice</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:24px;background:#f8fafc;color:#0f172a}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(600px,1fr));gap:18px;margin-top:16px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:7px 10px;text-align:left}}
th{{background:#f1f5f9;color:#334155}}
h1{{margin:0 0 6px 0;font-size:20px}}
.sub{{color:#475569;font-size:13px;margin-bottom:14px}}
</style></head><body>
<h1>M3D-18 · Reciprocal Cross-Modal Living Molecule↔Environment Coupled Lattice</h1>
<div class="sub">1,011 FDA drugs · 5 multi-ring-scaffold- &amp; cluster-disjoint folds × 3 draws · 469 intact groups · PRELIMINARY / EXPLORATORY</div>
<div class="card">
<table><thead><tr><th>Gate</th><th>Primary Arm</th><th>Held-Out Endpoint</th><th>Min Δ vs 31 Controls</th><th>Strongest Rival</th><th>Raw p</th><th>Holm-4 p</th><th>Verdict</th></tr></thead>
<tbody>{"".join(dec_rows)}</tbody></table>
</div>
<div class="grid">
<div class="card">{bars_svg("A1 · Env Q (Qwen) → Unseen 768-Label Pharmacology (%)", q_arms, a1_vals, "%", "#2563eb", a1_vals[0])}</div>
<div class="card">{bars_svg("A2 · Env Q (Qwen) → Unseen ZeroNN Top-10 (%)", q_arms, a2_vals, "%", "#0891b2", a2_vals[0])}</div>
<div class="card">{bars_svg("B1 · Env P (ATC-2) → Unseen Qwen L14 Top-10 (%)", p_arms, b1_vals, "%", "#7c3aed", b1_vals[0])}</div>
<div class="card">{bars_svg("B2 · Env P (ATC-2) → Unseen ZeroNN Top-10 (%)", p_arms, b2_vals, "%", "#0891b2", b2_vals[0])}</div>
</div>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="reciprocal01")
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

"""Self-contained zero-CDN HTML report renderer for M3D-22 (stereo3d01)."""
from __future__ import annotations

import html
from typing import Any, Dict, List


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "—"
    return f"{100.0 * float(v):.1f}%"


def _fmt_num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def _fmt_p(v: Any) -> str:
    if v is None:
        return "—"
    fv = float(v)
    if fv <= 0.0001:
        return "0.0001"
    return f"{fv:.4f}"


def _badge(status: str) -> str:
    s = str(status).upper()
    cls = "pass" if s == "PASS" else ("fail" if s in ("FAIL", "INVALID") else "info")
    return f'<span class="badge {cls}">{html.escape(s)}</span>'


def render_comparison_html(summary: Dict[str, Any]) -> str:
    """Render deterministic standalone HTML comparison report from summary.json."""
    gates = summary["gates"]
    gate_rows = []
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        g = gates[gid]
        gate_rows.append(
            f"<tr>"
            f"<td><strong>{gid}</strong></td>"
            f"<td>{html.escape(g['claim'])}</td>"
            f"<td>{_badge(g['verdict'])}</td>"
            f"<td>{_fmt_p(g['p_raw'])}</td>"
            f"<td>{_fmt_p(g['p_holm'])}</td>"
            f"<td>{html.escape(g['detail'])}</td>"
            f"</tr>"
        )

    # Cohort A molecular arms table
    mol_rows = []
    for arm, rec in summary["molecular"]["cohort_A_test"].items():
        b_rec = summary["molecular"]["cohort_B_test"].get(arm, {})
        mol_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(arm)}</code></td>"
            f"<td>{_fmt_pct(rec.get('ind_acc'))}</td>"
            f"<td>{_fmt_pct(rec.get('pair_acc'))}</td>"
            f"<td>{_fmt_num(rec.get('mse'), 4)}</td>"
            f"<td>{_fmt_pct(b_rec.get('ind_acc'))}</td>"
            f"<td>{_fmt_pct(b_rec.get('pair_acc'))}</td>"
            f"</tr>"
        )

    # Dual-7B LLM steering summary table (primary arm burg_resolvent_even3 + key comparators)
    llm_rows = []
    for mkey in ("qwen", "olmo2"):
        mdata = summary["llm"][mkey]
        for label, block_key in (
            ("Cohort A: Immediate K=0 (branch_single)", "A_k0__branch_single"),
            ("Cohort A: Full s1..8 (branch_single)", "A_full__branch_single"),
            ("Cohort A: Wording-blind dyn_post (s1..8)", "A_full__dyn_post"),
            ("Cohort A: Wording-blind const_post (s1..8)", "A_full__const_post"),
            ("Cohort A: Wording-blind dyn_with_colon (s1..8)", "A_full__dyn_with_colon"),
            ("Cohort A: Wording-blind const_with_colon (s1..8)", "A_full__const_with_colon"),
            ("Cohort A: Shared-prefix-only dyn_post (s1..7)", "A_full__dyn_post_prefix_only_s1_7"),
            ("Cohort B (A->B 0-recal): Shared sh1..4 (branch_single)", "B_shared__branch_single"),
            ("Cohort B (A->B 0-recal): Shared sh1..4 (dyn_with_colon)", "B_shared__dyn_with_colon"),
            ("Cohort B (A->B 0-recal): Ring rg1..4 (dyn_with_colon)", "B_ring__dyn_with_colon"),
        ):
            rec = mdata.get("burg_resolvent_even3", {}).get(block_key, {})
            if not rec:
                continue
            llm_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(mkey)}</strong></td>"
                f"<td>{html.escape(label)}</td>"
                f"<td>{_fmt_pct(rec.get('ind_acc'))}</td>"
                f"<td>{_fmt_pct(rec.get('pair_acc'))}</td>"
                f"<td>{_fmt_pct(rec.get('neg_ind_acc'))}</td>"
                f"<td>{_fmt_pct(rec.get('rev_gain'))}</td>"
                f"<td>{_fmt_num(rec.get('fdiv_eff'), 4)}</td>"
                f"</tr>"
            )

    # G6 Living Cavity MSE table
    g6_rows = []
    for cname, crec in summary["living_cavity"]["comparators"].items():
        g6_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(cname)}</code></td>"
            f"<td>{_fmt_num(crec.get('mse_A'), 5)}</td>"
            f"<td>{_fmt_pct(crec.get('ind_acc_A'))}</td>"
            f"<td>{_fmt_pct(crec.get('pair_acc_A'))}</td>"
            f"<td>{_fmt_num(crec.get('mse_B'), 5)}</td>"
            f"<td>{_fmt_num(crec.get('lam'), 4)}</td>"
            f"</tr>"
        )

    # Secondary Cohort C Chiral ledger table
    c_rows = []
    for arm, crec in summary["chiral_secondary"]["molecular_mirror"].items():
        ci = summary["chiral_secondary"]["molecular_indep"].get(arm, {})
        cq = summary["chiral_secondary"]["llm_mirror"]["qwen"].get(arm, {})
        co = summary["chiral_secondary"]["llm_mirror"]["olmo2"].get(arm, {})
        c_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(arm)}</code></td>"
            f"<td>{_fmt_pct(crec.get('ind_acc'))} / {_fmt_pct(crec.get('pair_acc'))}</td>"
            f"<td>{_fmt_pct(ci.get('ind_acc'))} / {_fmt_pct(ci.get('pair_acc'))}</td>"
            f"<td>{_fmt_pct(cq.get('ind_acc'))} (rev {_fmt_pct(cq.get('rev_gain'))})</td>"
            f"<td>{_fmt_pct(co.get('ind_acc'))} (rev {_fmt_pct(co.get('rev_gain'))})</td>"
            f"</tr>"
        )

    # Inline SVG bar chart comparing primary arm across G1..G5 key endpoints
    bars: List[tuple] = [
        ("G1 Mol A", summary["molecular"]["cohort_A_test"]["burg_resolvent_even3"]["ind_acc"]),
        ("G2 Qwen", summary["llm"]["qwen"]["burg_resolvent_even3"]["A_full__branch_single"]["ind_acc"]),
        ("G2 OLMo2", summary["llm"]["olmo2"]["burg_resolvent_even3"]["A_full__branch_single"]["ind_acc"]),
        ("G3 Qwen", summary["llm"]["qwen"]["burg_resolvent_even3"]["A_full__dyn_post"]["ind_acc"]),
        ("G3 OLMo2", summary["llm"]["olmo2"]["burg_resolvent_even3"]["A_full__dyn_post"]["ind_acc"]),
        ("G5 Qwen", summary["llm"]["qwen"]["burg_resolvent_even3"]["B_shared__branch_single"]["ind_acc"]),
        ("G5 OLMo2", summary["llm"]["olmo2"]["burg_resolvent_even3"]["B_shared__branch_single"]["ind_acc"]),
    ]
    svg_bars = []
    bw = 74
    gap = 20
    x0 = 56
    chart_h = 180
    y_top = 24
    for idx, (lbl, val) in enumerate(bars):
        v = max(0.0, min(1.0, float(val)))
        h_px = v * chart_h
        x = x0 + idx * (bw + gap)
        y = y_top + chart_h - h_px
        color = "#1f7a6d" if v > 0.55 else "#b8563a"
        svg_bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h_px:.1f}" rx="4" fill="{color}" />'
            f'<text x="{x + bw / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="11" fill="currentColor">{100*v:.1f}%</text>'
            f'<text x="{x + bw / 2:.1f}" y="{y_top + chart_h + 18}" text-anchor="middle" font-size="11" fill="currentColor">{html.escape(lbl)}</text>'
        )
    y_chance = y_top + chart_h * 0.5
    y_thresh = y_top + chart_h * 0.45
    svg_w = x0 + len(bars) * (bw + gap) + 20
    svg_html = (
        f'<svg viewBox="0 0 {svg_w} {y_top + chart_h + 36}" width="100%" style="max-width:{svg_w}px;display:block;margin:12px 0;">'
        f'<line x1="40" y1="{y_chance:.1f}" x2="{svg_w - 10}" y2="{y_chance:.1f}" stroke="#888" stroke-dasharray="4 4" />'
        f'<text x="36" y="{y_chance + 4:.1f}" text-anchor="end" font-size="10" fill="#888">50%</text>'
        f'<line x1="40" y1="{y_thresh:.1f}" x2="{svg_w - 10}" y2="{y_thresh:.1f}" stroke="#c27c1b" stroke-dasharray="2 3" />'
        f'<text x="36" y="{y_thresh + 4:.1f}" text-anchor="end" font-size="10" fill="#c27c1b">55%</text>'
        + "".join(svg_bars)
        + "</svg>"
    )

    p_liv = summary["living_cavity"]["trajectory"]["p_end"]
    ch_names = summary["living_cavity"]["channel_names"]
    p_str = ", ".join(f"{n}: {w:.3f}" for n, w in zip(ch_names, p_liv))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>M3D-22 (stereo3d01) — 3D Spectral Geometry &amp; Causal Frame-Transport Report</title>
<style>
  :root {{ color-scheme: light dark; --bg: #fafaf8; --fg: #1c1f24; --muted: #5a6370; --card: #ffffff; --border: #dce1e8; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #12151a; --fg: #e8ecf2; --muted: #98a2b3; --card: #1a1f27; --border: #2c3440; }}
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); max-width: 1080px; margin: 0 auto; padding: 24px; line-height: 1.5; }}
  h1, h2 {{ margin-top: 1.4em; }}
  .meta {{ color: var(--muted); font-size: 0.92rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
  .badge.pass {{ background: #1d6f5f; color: #fff; }}
  .badge.fail {{ background: #a83e2b; color: #fff; }}
  .badge.info {{ background: #475569; color: #fff; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88em; }}
</style>
</head>
<body>
<h1>M3D-22 (<code>stereo3d01</code>) — 3D Spectral Geometry, Burg Coherence Capital &amp; Causal Frame Transport</h1>
<p class="meta">Evidence tier: <strong>PRELIMINARY / EXPLORATORY</strong> · Lean 4 companion: <code>Stereo3DSpectral.lean</code> (9/9 theorems, 0 sorry) · Dual 7B frozen recipients: Qwen2.5-7B (cut21) &amp; OLMo-2-1124-7B (cut24)</p>

<div class="card">
  <h2>Confirmatory Gates (G1–G6, Holm-6 at &alpha; = 0.05)</h2>
  {svg_html}
  <table>
    <thead><tr><th>Gate</th><th>Preregistered Claim</th><th>Verdict</th><th>Raw p</th><th>Holm p</th><th>Detail</th></tr></thead>
    <tbody>{''.join(gate_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Molecular Generalization (Cohort A Held-Out &amp; Zero-Recalibration Cohort B Rings)</h2>
  <table>
    <thead><tr><th>Arm</th><th>Cohort A Ind</th><th>Cohort A Pair</th><th>Cohort A MSE</th><th>Cohort B Ind (0-recal)</th><th>Cohort B Pair (0-recal)</th></tr></thead>
    <tbody>{''.join(mol_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Dual-7B Causal Steering — Primary Arm (<code>burg_resolvent_even3</code>)</h2>
  <table>
    <thead><tr><th>Model</th><th>Evaluation Block &amp; Mode</th><th>Ind (I)</th><th>Pair (A)</th><th>Negated I</th><th>Rev (I-Neg)</th><th>First-Div Eff</th></tr></thead>
    <tbody>{''.join(llm_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Gate G6 — Richness-Regularized Living Cavity (5 Channels)</h2>
  <p class="meta">Learned interior weights: <code>{html.escape(p_str)}</code> · Certified: <strong>{summary["living_cavity"]["trajectory"]["certified"]}</strong> · Refine dx: <code>{_fmt_num(summary["living_cavity"]["trajectory"]["refine_dx_inf"], 7)}</code> · Refine dE: <code>{_fmt_num(summary["living_cavity"]["trajectory"]["refine_dE"], 9)}</code></p>
  <table>
    <thead><tr><th>Comparator</th><th>Held-Out A MSE</th><th>A Ind</th><th>A Pair</th><th>Cohort B MSE</th><th>&lambda;</th></tr></thead>
    <tbody>{''.join(g6_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Dedicated Secondary Evidence Ledger — Cohort C (Chiral R/S)</h2>
  <table>
    <thead><tr><th>Arm</th><th>Mirror Mol (I / A)</th><th>Indep-Conf Mol (I / A)</th><th>Qwen Mirror ch1..4</th><th>OLMo-2 Mirror ch1..4</th></tr></thead>
    <tbody>{''.join(c_rows)}</tbody>
  </table>
</div>
</body>
</html>
"""

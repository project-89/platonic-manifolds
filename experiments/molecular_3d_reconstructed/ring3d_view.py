"""Self-contained zero-CDN HTML report renderer for M3D-23 (ring3d01)."""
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
    if fv < 0.0001:
        return f"{fv:.2e}"
    return f"{fv:.4f}"


def _badge(status: str) -> str:
    s = str(status).upper()
    cls = "pass" if s == "PASS" else ("fail" if s in ("FAIL", "INVALID") else "info")
    return f'<span class="badge {cls}">{html.escape(s)}</span>'


def render_ring3d_html(summary: Dict[str, Any]) -> str:
    """Render deterministic standalone HTML comparison report from M3D-23 summary.json."""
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

    # Three-Rung Molecular Transfer Ladder Table
    mol_rows = []
    mol_A = summary["molecular"]["cohort_A_test"]
    mol_B = summary["molecular"]["cohort_B_test_single"]
    for arm in mol_A:
        a_rec = mol_A[arm]
        b_rec = mol_B.get(arm, {})
        mol_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(arm)}</code></td>"
            f"<td>{_fmt_pct(a_rec.get('ind_acc'))} / {_fmt_pct(a_rec.get('pair_acc'))}</td>"
            f"<td>{_fmt_pct(b_rec.get('ind_acc'))} / {_fmt_pct(b_rec.get('pair_acc'))}</td>"
            f"<td>{_fmt_num(b_rec.get('mse'), 4)}</td>"
            f"</tr>"
        )

    # Dual-7B LLM Steering Table (normal_bundle_resolvent + key comparators)
    llm_rows = []
    for mkey in ("qwen", "olmo2"):
        mdata = summary["llm"][mkey]
        for label, arm, block_key in (
            ("G3: Shared sh1..6 on Cohort A (branch_single)", "normal_bundle_resolvent", "A_shared__branch_single"),
            ("G3: Shared sh1..6 on Cohort B single (branch_single)", "normal_bundle_resolvent", "B_shared__branch_single"),
            ("G4: Ring rg1..8 on Cohort B single (dyn_post)", "normal_bundle_resolvent", "B_ring__dyn_post"),
            ("G4 Ctrl: Ring rg1..8 (const_post)", "normal_bundle_resolvent", "B_ring__const_post"),
            ("G4 Diag: Ring rg1..8 (dyn_post_prefix_only)", "normal_bundle_resolvent", "B_ring__dyn_post_prefix_only"),
            ("G4 Upper: Ring rg1..8 (branch_single)", "normal_bundle_resolvent", "B_ring__branch_single"),
            ("Rung 2: Ring rg1..8 via metric_ratio_3d2d (dyn_post)", "metric_ratio_3d2d", "B_ring__dyn_post"),
            ("Rung 1: Ring rg1..8 via global_direct_even3 (dyn_post)", "global_direct_even3", "B_ring__dyn_post"),
        ):
            rec = mdata.get(arm, {}).get(block_key, {})
            if not rec:
                continue
            llm_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(mkey)}</strong></td>"
                f"<td>{html.escape(label)}</td>"
                f"<td>{_fmt_pct(rec.get('ind_acc'))}</td>"
                f"<td>{_fmt_pct(rec.get('pair_acc'))}</td>"
                f"<td>{_fmt_pct(rec.get('rev_gain'))}</td>"
                f"<td>{_fmt_num(rec.get('fdiv_eff'), 4)}</td>"
                f"<td>{rec.get('breadth_pass', 0)}/{rec.get('breadth_total', 0)}</td>"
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
            f"<td>{_fmt_num(crec.get('mse_B'), 5)}</td>"
            f"<td>{_fmt_pct(crec.get('ind_acc_B'))}</td>"
            f"<td>{_fmt_num(crec.get('lam'), 4)}</td>"
            f"</tr>"
        )

    # G5 Chiral table
    c_rows = []
    for arm, ci in summary["chiral"]["molecular_indep"].items():
        cm = summary["chiral"]["molecular_mirror"].get(arm, {})
        cq = summary["chiral"]["llm_indep"]["qwen"].get(arm, {})
        co = summary["chiral"]["llm_indep"]["olmo2"].get(arm, {})
        c_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(arm)}</code></td>"
            f"<td>{_fmt_pct(ci.get('ind_acc'))} / {_fmt_pct(ci.get('pair_acc'))}</td>"
            f"<td>{_fmt_pct(cm.get('ind_acc'))} / {_fmt_pct(cm.get('pair_acc'))}</td>"
            f"<td>{_fmt_pct(cq.get('ind_acc'))} (rev {_fmt_pct(cq.get('rev_gain'))})</td>"
            f"<td>{_fmt_pct(co.get('ind_acc'))} (rev {_fmt_pct(co.get('rev_gain'))})</td>"
            f"</tr>"
        )

    # Inline SVG bar chart comparing the 3-Rung Ladder + G3/G4/G5 key endpoints
    bars: List[tuple] = [
        ("R1 Glob B", mol_B.get("global_direct_even3", {}).get("ind_acc", 0.5)),
        ("R2 Met B", mol_B.get("metric_ratio_3d2d", {}).get("ind_acc", 0.5)),
        ("R3 Norm B", mol_B.get("normal_bundle_resolvent", {}).get("ind_acc", 0.5)),
        ("G3 Qwen B", summary["llm"]["qwen"]["normal_bundle_resolvent"]["B_shared__branch_single"]["ind_acc"]),
        ("G3 OLMo B", summary["llm"]["olmo2"]["normal_bundle_resolvent"]["B_shared__branch_single"]["ind_acc"]),
        ("G4 Qwen B", summary["llm"]["qwen"]["normal_bundle_resolvent"]["B_ring__dyn_post"]["ind_acc"]),
        ("G4 OLMo B", summary["llm"]["olmo2"]["normal_bundle_resolvent"]["B_ring__dyn_post"]["ind_acc"]),
        ("G5 Mol C", summary["chiral"]["molecular_indep"]["chiral_direct_clifford"]["ind_acc"]),
        ("Diag Q C", summary["chiral"]["llm_indep"]["qwen"]["chiral_direct_clifford"]["ind_acc"]),
        ("Diag O C", summary["chiral"]["llm_indep"]["olmo2"]["chiral_direct_clifford"]["ind_acc"]),
    ]
    svg_bars = []
    bw = 66
    gap = 16
    x0 = 52
    chart_h = 180
    y_top = 24
    for idx, (lbl, val) in enumerate(bars):
        v = max(0.0, min(1.0, float(val)))
        h_px = v * chart_h
        x = x0 + idx * (bw + gap)
        y = y_top + chart_h - h_px
        color = "#1f7a6d" if v > 0.65 else ("#d9822b" if v > 0.55 else "#b8563a")
        svg_bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h_px:.1f}" rx="4" fill="{color}" />'
            f'<text x="{x + bw / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="11" fill="currentColor">{100*v:.1f}%</text>'
            f'<text x="{x + bw / 2:.1f}" y="{y_top + chart_h + 18}" text-anchor="middle" font-size="10.5" fill="currentColor">{html.escape(lbl)}</text>'
        )
    y_chance = y_top + chart_h * 0.5
    svg_w = x0 + len(bars) * (bw + gap) + 18
    svg_html = (
        f'<svg viewBox="0 0 {svg_w} {y_top + chart_h + 34}" width="100%" style="max-width:{svg_w}px;display:block;margin:12px 0;">'
        f'<line x1="38" y1="{y_chance:.1f}" x2="{svg_w - 10}" y2="{y_chance:.1f}" stroke="#888" stroke-dasharray="4 4" />'
        f'<text x="34" y="{y_chance + 4:.1f}" text-anchor="end" font-size="10" fill="#888">50%</text>'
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
<title>M3D-23 (ring3d01) — Normal-Bundle Resolvent Transport &amp; Cross-Motif Steering Report</title>
<style>
  :root {{ color-scheme: light dark; --bg: #fafaf8; --fg: #1c1f24; --muted: #5a6370; --card: #ffffff; --border: #dce1e8; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #12151a; --fg: #e8ecf2; --muted: #98a2b3; --card: #1a1f27; --border: #2c3440; }}
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); max-width: 1120px; margin: 0 auto; padding: 24px; line-height: 1.5; }}
  h1, h2 {{ margin-top: 1.3em; }}
  .meta {{ color: var(--muted); font-size: 0.92rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.90rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
  .badge.pass {{ background: #1d6f5f; color: #fff; }}
  .badge.fail {{ background: #a83e2b; color: #fff; }}
  .badge.info {{ background: #475569; color: #fff; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em; }}
</style>
</head>
<body>
<h1>M3D-23 (<code>ring3d01</code>) — Unified Normal-Bundle Resolvent Transport, Cross-Motif Steering &amp; Chiral Parity</h1>
<p class="meta">Evidence tier: <strong>PRELIMINARY / EXPLORATORY</strong> · Lean 4 companion: <code>NormalBundleTransport.lean</code> (15/15 theorems, 0 sorry) · Dual 7B frozen recipients: Qwen2.5-7B (cut21) &amp; OLMo-2-1124-7B (cut24)</p>

<div class="card">
  <h2>Confirmatory Gates (G1–G6, Holm-6 at &alpha; = 0.05)</h2>
  {svg_html}
  <table>
    <thead><tr><th>Gate</th><th>Preregistered Claim</th><th>Verdict</th><th>Raw p</th><th>Holm p</th><th>Detail</th></tr></thead>
    <tbody>{''.join(gate_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Three-Rung Cross-Motif Molecular Transfer Ladder (Alkene A &rarr; Saturated Ring B, Zero B Labels)</h2>
  <table>
    <thead><tr><th>Arm</th><th>Cohort A Test (Ind / Pair)</th><th>Cohort B Single Test (Ind / Pair)</th><th>Cohort B MSE</th></tr></thead>
    <tbody>{''.join(mol_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Dual-7B Causal Steering (G3 Shared &amp; G4 Ring Wording-Blind <code>dyn_post</code>)</h2>
  <table>
    <thead><tr><th>Model</th><th>Evaluation Arm &amp; Block</th><th>Ind (I)</th><th>Pair (A)</th><th>Rev (I-Neg)</th><th>First-Div Eff</th><th>Breadth</th></tr></thead>
    <tbody>{''.join(llm_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Gate G6 — Living Richness CLR Channel-Selection Transfer (Calibrated on Cohort A Only)</h2>
  <p class="meta">Learned interior weights: <code>{html.escape(p_str)}</code> · Certified: <strong>{summary["living_cavity"]["trajectory"]["certified"]}</strong> · Refine dx: <code>{_fmt_num(summary["living_cavity"]["trajectory"]["refine_dx_inf"], 7)}</code></p>
  <table>
    <thead><tr><th>Comparator</th><th>A Test MSE</th><th>A Ind</th><th>B Single MSE</th><th>B Ind</th><th>&lambda;</th></tr></thead>
    <tbody>{''.join(g6_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Gate G5 &amp; Secondary Diagnostic — Chiral R/S Molecular Generalization &amp; Dual-7B Diagnostic Steering</h2>
  <table>
    <thead><tr><th>Arm</th><th>Indep Conf Mol (I / A)</th><th>Mirror Mol (I / A)</th><th>Qwen Indep ch1..6</th><th>OLMo-2 Indep ch1..6</th></tr></thead>
    <tbody>{''.join(c_rows)}</tbody>
  </table>
</div>
</body>
</html>
"""

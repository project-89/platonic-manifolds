"""M3D-19 Interactive HTML View. Standalone zero-CDN summary dashboard across Part B1, B2 & Part A."""

import html
import json


def _fmt_pp(val):
    return f"{100.0 * val:.2f}%"


def _fmt_dpp(val):
    return f"{100.0 * val:+.2f} pp"


def _fmt_ci(ci):
    return f"[{100.0 * ci[0]:+.2f}, {100.0 * ci[1]:+.2f}]"


def _fmt_p(p):
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.2e}"


def render(summary):
    """Render deterministic standalone zero-CDN HTML comparison report for M3D-19."""
    decs = summary["decisions"]
    b1 = summary["part_b1"]
    b2 = summary["part_b2"]
    pa = summary["part_a"]
    prov = summary["provenance"]

    # Primary Part-B Holm-4 gate cards
    gate_cards = []
    for gid in ("G1", "G2", "G3", "G4"):
        g = decs[gid]
        badge = "pass" if g["verdict"] == "PASS" else "null"
        comp_rows = []
        for comp, st in g["components"].items():
            comp_rows.append(
                f"<tr><td>{html.escape(comp)}</td>"
                f"<td class='num'>{_fmt_dpp(st['delta'])}</td>"
                f"<td class='num'>{_fmt_ci(st['interval'])}</td>"
                f"<td class='num'>{_fmt_p(st['p_1sided'])}</td>"
                f"<td class='num'>{st['wins']}/{st['losses']}/{st['ties']}</td></tr>"
            )
        gate_cards.append(f"""
        <div class="card">
          <div class="card-head">
            <h3>{gid} · {html.escape(g['cohort'])} ({html.escape(g['endpoint'])})</h3>
            <span class="badge {badge}">{html.escape(g['verdict'])}</span>
          </div>
          <p class="sub">Primary: <code>{html.escape(g['primary'])}</code> ·
             min &Delta; = <b>{_fmt_dpp(g['min_delta'])}</b> ·
             min CI<sub>lo</sub> = <b>{_fmt_dpp(g['min_ci_lo'])}</b> ·
             p<sub>raw</sub> = {_fmt_p(g['p_raw'])} ·
             p<sub>Holm-4</sub> = <b>{_fmt_p(g['p_holm4'])}</b></p>
          <table>
            <thead><tr><th>Comparator</th><th class="num">&Delta;</th><th class="num">95% Group CI</th><th class="num">p (1-sided)</th><th class="num">W/L/T</th></tr></thead>
            <tbody>{''.join(comp_rows)}</tbody>
          </table>
        </div>""")

    # Key arm comparison table across B1, B2, and Part A
    arm_order = [
        "sparse_live_2d", "sparse_fixed_2d", "sparse_autonomous", "sparse_autonomous_frozen_k",
        "full_degree_fixed", "full_centered_equilibrium",
        "full_coherence_live", "full_coherence_frozen", "full_coherence_gain",
        "full_coherence_rank0", "full_coherence_frozrank", "full_coherence_frozrank_tieavg",
        "sparse_d1_3d", "sparse_d1_graph", "sparse_d1_sham",
        "full_d1_3d", "full_d1_graph", "full_d1_sham",
        "static_nw_full", "static_profile_full",
        "static_kridge_full_g001", "static_kridge_full_g01", "static_kridge_full_g1", "static_kridge_full_g10",
        "static_ridge_bath_g001", "static_ridge_bath_g01", "static_ridge_bath_g1", "static_ridge_bath_g10",
    ]
    arm_rows = []
    for arm in arm_order:
        b1_r = _fmt_pp(b1["classes"]["available"][arm]["mean"])
        b2_q = _fmt_pp(b2["retrieval"][arm]["qwen"]["top10"])
        b2_sq = _fmt_pp(b2["retrieval"][arm]["strict_qwen"]["top10"])
        b2_sp = _fmt_pp(b2["retrieval"][arm]["strict_spell_qwen"]["top10"])
        b2_z = _fmt_pp(b2["retrieval"][arm]["zeronn"]["top10"])
        pa_r = _fmt_pp(pa["classes"]["available"][arm]["mean"])
        pa_q = _fmt_pp(pa["retrieval"][arm]["qwen"]["top10"])
        pa_z = _fmt_pp(pa["retrieval"][arm]["zeronn"]["top10"])
        arm_rows.append(
            f"<tr><td><code>{html.escape(arm)}</code></td>"
            f"<td class='num'>{b1_r}</td>"
            f"<td class='num'>{b2_q}</td><td class='num'>{b2_sq}</td><td class='num'>{b2_sp}</td><td class='num'>{b2_z}</td>"
            f"<td class='num muted'>{pa_r}</td><td class='num muted'>{pa_q}</td><td class='num muted'>{pa_z}</td></tr>"
        )

    # Bar chart payload for SVG visual
    chart_arms = [
        ("Sparse Live 2D", "sparse_live_2d", "#64748b"),
        ("Full Degree Fixed", "full_degree_fixed", "#94a3b8"),
        ("Full Centered Eq", "full_centered_equilibrium", "#0284c7"),
        ("Full Living CLR", "full_coherence_live", "#0ea5e9"),
        ("Full Frozen-K", "full_coherence_frozen", "#38bdf8"),
        ("Full FrozRank", "full_coherence_frozrank", "#7dd3fc"),
        ("Sparse D1 3D", "sparse_d1_3d", "#10b981"),
        ("Sparse D1 Graph", "sparse_d1_graph", "#6ee7b7"),
        ("Full D1 3D", "full_d1_3d", "#059669"),
        ("Full D1 Graph", "full_d1_graph", "#a7f3d0"),
        ("KRidge Full g001", "static_kridge_full_g001", "#f59e0b"),
        ("KRidge Full g01", "static_kridge_full_g01", "#fbbf24"),
        ("Bath Ridge g01", "static_ridge_bath_g01", "#f97316"),
    ]

    def svg_bars(title, items):
        max_v = max(v for _, v, _ in items) * 1.15
        h_row = 24
        h_tot = 34 + len(items) * h_row
        bars = []
        for idx, (lbl, val, col) in enumerate(items):
            y = 26 + idx * h_row
            w = 340.0 * (val / max(max_v, 1e-9))
            bars.append(
                f"<text x='145' y='{y+15}' text-anchor='end' fill='#cbd5e1' font-size='11'>{html.escape(lbl)}</text>"
                f"<rect x='152' y='{y+3}' width='{w:.1f}' height='16' rx='3' fill='{col}'/>"
                f"<text x='{158+w:.1f}' y='{y+15}' fill='#f8fafc' font-size='11' font-weight='600'>{_fmt_pp(val)}</text>"
            )
        return (
            f"<div class='chart-box'><h4>{html.escape(title)}</h4>"
            f"<svg viewBox='0 0 560 {h_tot}' width='100%'>{''.join(bars)}</svg></div>"
        )

    svg_b1 = svg_bars(f"Part B1 · Fresh Pharmacology Macro Recall (n={b1['n']}, {b1['n_classes']} classes)",
                      [(lbl, b1["classes"]["available"][a]["mean"], col) for lbl, a, col in chart_arms])
    svg_b2 = svg_bars(f"Part B2 · Fresh Qwen2.5-7B Top-10 Retrieval (n={b2['n']})",
                      [(lbl, b2["retrieval"][a]["qwen"]["top10"], col) for lbl, a, col in chart_arms])
    svg_pa_r = svg_bars(f"Part A Bridge · 1,011 FDA Macro Recall R768 (Exploratory)",
                        [(lbl, pa["classes"]["available"][a]["mean"], col) for lbl, a, col in chart_arms])
    svg_pa_q = svg_bars(f"Part A Bridge · 1,011 FDA Qwen2.5-1.5B Top-10 (Exploratory)",
                        [(lbl, pa["retrieval"][a]["qwen"]["top10"], col) for lbl, a, col in chart_arms])

    # Physics summary table across B1, B2, A
    phys_rows = []
    for label, p in (("Part B1 (fresh ATC-2)", b1["physics"]),
                     ("Part B2 (fresh Qwen2.5-7B)", b2["physics"]),
                     ("Part A (1,011 bridge)", pa["physics"])):
        bd = p["bond"]
        phys_rows.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td class='num'>{'PASS' if p['all_live_certified'] and p['all_froz_certified'] else 'FAIL'}</td>"
            f"<td class='num'>{p['total_live_bisections']}/{p['total_froz_bisections']}</td>"
            f"<td class='num'>{bd['x_min']['min']:.4f}</td>"
            f"<td class='num'>{p['eq_pos_spec_pr']['median']:.1f}</td>"
            f"<td class='num'>{p['eq_pr_centered']['median']:.1f} &rarr; {p['live_pr_centered']['median']:.1f}</td>"
            f"<td class='num'>{bd['eff_deg_init']['median']:.1f} &rarr; {bd['eff_deg_final']['median']:.1f}</td>"
            f"<td class='num'>{100*bd['share_top25_init']['median']:.1f}% &rarr; {100*bd['share_top25_final']['median']:.1f}%</td>"
            f"<td class='num'>{100*bd['frac_lt_half']['median']:.1f}%</td>"
            f"<td class='num'>{bd['live_vs_shadow_spearman']['median']:.4f}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>M3D-19 · Full-Field Living Coherence & Fresh-Cohort 3D Confirmation</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; line-height: 1.45; }}
  h1, h2, h3, h4 {{ margin: 0 0 10px 0; color: #f8fafc; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; margin-bottom: 22px; }}
  .card, .chart-box {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .badge {{ padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge.pass {{ background: #065f46; color: #6ee7b7; }}
  .badge.null {{ background: #334155; color: #cbd5e1; }}
  .sub {{ color: #cbd5e1; font-size: 13px; margin: 0 0 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ color: #94a3b8; }}
  code {{ color: #38bdf8; font-size: 12px; }}
  .section {{ margin-top: 26px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>M3D-19 · Full-Field Living Coherence Capital &amp; Out-of-Sample 3D Electron-Density Confirmation</h1>
  <div class="meta">
    Locked commit <code>{html.escape(prov['git_head'][:12])}</code> ·
    Bundle SHA-256 <code>{html.escape(prov['pre_run_bundle_sha256'][:16])}</code> ·
    Part B1 fresh ATC-2 (n={b1['n']}, {b1['n_classes']} classes, {b1['n_groups']} groups) ·
    Part B2 fresh Qwen2.5-7B/ZeroNN (n={b2['n']}, {b2['n_groups']} groups, {b2['n_strict_stem']} strict-stem) ·
    Part A 1,011 FDA bridge (PRELIMINARY / EXPLORATORY)
  </div>

  <h2>Preregistered Part-B Primary Decisions (Holm&ndash;Bonferroni m = 4, &alpha; = 0.05)</h2>
  <div class="grid-2">{''.join(gate_cards)}</div>

  <div class="section">
    <h2>Visual Comparison Across Fresh Cohorts (Part B) &amp; Historical Bridge (Part A)</h2>
    <div class="grid-2">{svg_b1}{svg_b2}{svg_pa_r}{svg_pa_q}</div>
  </div>

  <div class="section card">
    <h2>Dense Full-Field Living Physics &amp; Certification Diagnostics</h2>
    <table>
      <thead>
        <tr>
          <th>Cohort</th><th class="num">Cert</th><th class="num">Bisect L/F</th>
          <th class="num">min x(T)</th><th class="num">Pos-Spec PR</th>
          <th class="num">Cent PR 0&rarr;T</th><th class="num">Eff Deg 0&rarr;T</th>
          <th class="num">Top-25 Share 0&rarr;T</th><th class="num">&lt;0.5 w<sub>0</sub></th>
          <th class="num">Live-Shad &rho;</th>
        </tr>
      </thead>
      <tbody>{''.join(phys_rows)}</tbody>
    </table>
  </div>

  <div class="section card">
    <h2>Complete 28-Arm Scoreboard (Part B1, Part B2, Part A Bridge)</h2>
    <table>
      <thead>
        <tr>
          <th>Arm</th>
          <th class="num">B1 Recall</th>
          <th class="num">B2 Q10</th><th class="num">B2 Strict</th><th class="num">B2 SpellSub</th><th class="num">B2 ZeroNN</th>
          <th class="num muted">A R768</th><th class="num muted">A Q10</th><th class="num muted">A ZeroNN</th>
        </tr>
      </thead>
      <tbody>{''.join(arm_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""

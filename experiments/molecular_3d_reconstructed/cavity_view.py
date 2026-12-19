"""M3D-21 View. Standalone zero-CDN HTML/SVG visual report with full inference qualifications and unclipped axes."""

import html
import numpy as np

from .cavity_physics import CHANNEL_NAMES, SWITCH_CHECKPOINTS
from .cavity_transfer import CORE_COMPARATORS, H4_COMPARATORS, H5_COMPARATORS, SCALAR_ARMS


def _esc(val):
    return html.escape(str(val), quote=True)


def _fmt(v, digits=3):
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def _fmt_p(p):
    if p is None:
        return "—"
    p = float(p)
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _render_channel_svg(living_physics):
    """SVG grouped bar chart showing 10-channel composition p_l (%) across 5 untouched environments."""
    envs = [
        ("D1 Hydration (dg)", living_physics["d1_dg"]["p_comp"], "#2563eb"),
        ("D1 Melting Pt (mp)", living_physics["d1_mp"]["p_comp"], "#dc2626"),
        ("D2 Solid/Liquid", living_physics["d2_state"]["p_comp"], "#059669"),
        ("D3 Qwen2.5-7B", living_physics["d3_qwen"]["p_comp"], "#7c3aed"),
        ("D3 ZeroNN", living_physics["d3_zeronn"]["p_comp"], "#d97706"),
    ]
    w, h = 920, 340
    ml, mr, mt, mb = 58, 22, 48, 72
    pw, ph = w - ml - mr, h - mt - mb
    max_pct = max(100.0 * max(e[1].values()) for e in envs)
    ymax = max(25.0, float(np.ceil(max_pct / 5.0) * 5.0 + 5.0))

    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">',
        f'<text x="{ml}" y="22" font-size="14" font-weight="700" fill="#0f172a">Living Onsager-Cavity Channel Specialization Across 5 Untouched Environments</text>',
    ]
    # Legend
    lx = ml
    for label, _, color in envs:
        lines.append(f'<rect x="{lx}" y="30" width="10" height="10" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 14}" y="39" font-size="10.5" fill="#334155">{_esc(label)}</text>')
        lx += 168

    # Horizontal grid + y labels
    for tick in np.linspace(0.0, ymax, 6):
        y = mt + ph * (1.0 - tick / ymax)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#64748b">{tick:.0f}%</text>')

    # Uniform 10% reference line
    y10 = mt + ph * (1.0 - 10.0 / ymax)
    lines.append(f'<line x1="{ml}" y1="{y10:.1f}" x2="{ml + pw}" y2="{y10:.1f}" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml + pw - 2}" y="{y10 - 4:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">Uniform 10%</text>')

    # Bars
    n_ch = len(CHANNEL_NAMES)
    grp_w = pw / float(n_ch)
    bar_w = (grp_w - 12.0) / float(len(envs))
    for ci, cname in enumerate(CHANNEL_NAMES):
        gx = ml + ci * grp_w + 6.0
        for ei, (_, pmap, color) in enumerate(envs):
            pct = 100.0 * float(pmap[cname])
            bh = ph * (pct / ymax)
            bx = gx + ei * bar_w
            by = mt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_w - 1.5, 2.0):.1f}" height="{bh:.1f}" rx="1.5" fill="{color}" opacity="0.9"/>')
        cx = ml + (ci + 0.5) * grp_w
        lines.append(f'<text x="{cx:.1f}" y="{mt + ph + 16}" text-anchor="end" transform="rotate(-28 {cx:.1f} {mt + ph + 16})" font-size="10.5" fill="#1e293b">{_esc(cname)}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.2"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _render_switch_svg(d1_switching):
    """Side-by-side SVG trajectory charts for dg -> mp and mp -> dg switching (equal-component MAE over t)."""
    w, h = 920, 320
    arms = [
        ("switch_live", "switch_live", "#2563eb", "2.6", ""),
        ("cold_B", "cold_B (fresh)", "#059669", "1.8", "5,3"),
        ("wrong_env_frozen", "wrong_env_frozen", "#64748b", "1.8", "2,3"),
        ("switch_gamma_only", "switch_gamma_only", "#d97706", "1.8", ""),
        ("switch_shadow", "switch_shadow", "#dc2626", "1.6", "6,2"),
        ("switch_sham", "switch_sham (16-mean)", "#9333ea", "1.6", "3,2"),
    ]
    panels = [
        ("dg_to_mp", "Switch: Hydration (dg) → Melting Pt (mp)", "mp Comp-MAE (°C)", 54, 430),
        ("mp_to_dg", "Switch: Melting Pt (mp) → Hydration (dg)", "dg Comp-MAE (kcal/mol)", 510, 886),
    ]
    mt, mb = 62, 46
    ph = h - mt - mb
    ts = [float(t) for t in SWITCH_CHECKPOINTS]
    t_max = max(ts)

    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">',
        '<text x="54" y="22" font-size="14" font-weight="700" fill="#0f172a">D1 Non-Stationary Environmental Switching Trajectories (t ∈ [0, 256])</text>',
    ]
    lx = 54
    for _, label, color, sw, dash in arms:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="36" x2="{lx + 18}" y2="36" stroke="{color}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{lx + 22}" y="40" font-size="10" fill="#334155">{_esc(label)}</text>')
        lx += 144

    for key, title, ylabel, x0, x1 in panels:
        pw = x1 - x0
        ck = d1_switching[key]["checkpoints"]
        vals = [
            ck[a][str(t)]["comp_mae"]
            for a, _, _, _, _ in arms
            for t in SWITCH_CHECKPOINTS
            if ck[a][str(t)]["comp_mae"] is not None
        ]
        vmin, vmax = float(min(vals)), float(max(vals))
        pad = max(0.08 * (vmax - vmin), 1e-3)
        ylo, yhi = max(0.0, vmin - pad), vmax + pad

        lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{mt - 6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">{_esc(title)}</text>')
        for tick in np.linspace(ylo, yhi, 5):
            y = mt + ph * (1.0 - (tick - ylo) / (yhi - ylo))
            lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            lines.append(f'<text x="{x0 - 6}" y="{y + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{tick:.2f}</text>')
        for t in SWITCH_CHECKPOINTS:
            px = x0 + pw * (float(t) / t_max)
            lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#f1f5f9" stroke-width="1"/>')
            lines.append(f'<text x="{px:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="9.5" fill="#64748b">t={t}</text>')

        for arm_key, _, color, sw, dash in arms:
            if any(ck[arm_key][str(t)]["comp_mae"] is None for t in SWITCH_CHECKPOINTS):
                continue
            pts = []
            for t in SWITCH_CHECKPOINTS:
                px = x0 + pw * (float(t) / t_max)
                val = float(ck[arm_key][str(t)]["comp_mae"])
                py = mt + ph * (1.0 - (val - ylo) / (yhi - ylo))
                pts.append(f"{px:.1f},{py:.1f}")
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{da} points="{" ".join(pts)}"/>')
            for pt in pts:
                cx, cy = pt.split(",")
                lines.append(f'<circle cx="{cx}" cy="{cy}" r="2.6" fill="{color}"/>')

        lines.append(f'<rect x="{x0}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
        lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="9.5" fill="#475569">{_esc(ylabel)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def render_comparison_html(summary):
    """Render standalone zero-CDN HTML report for M3D-21 (cavity01)."""
    decs = summary["decisions"]
    cust = summary["custody"]
    inf = summary["inference_params"]

    gate_rows = []
    for gkey, g in decs.items():
        badge_cls = "pass" if g["verdict"] == "PASS" else ("invalid" if g["verdict"] == "INVALID" else "null")
        gate_rows.append(
            f"<tr><td><code>{_esc(gkey)}</code></td>"
            f"<td>{g['n_raw_sig']}/{g['n_contrasts']} (pos: {g['n_positive']}/{g['n_contrasts']})</td>"
            f"<td>{_fmt(g['min_delta'], 4)} <small>({_esc(g['min_delta_comparator'])})</small></td>"
            f"<td>{_fmt_p(g['max_p_raw'])} <small>({_esc(g['max_p_comparator'])})</small></td>"
            f"<td>{_fmt_p(g['p_holm5'])}</td>"
            f'<td><span class="badge {badge_cls}">{_esc(g["verdict"])}</span></td></tr>'
        )

    d1_rows = []
    for arm in SCALAR_ARMS:
        dg = summary["d1"]["fixed_scores"]["dg"][arm]
        mp = summary["d1"]["fixed_scores"]["mp"][arm]
        d2 = summary["d2"]["fixed_scores"][arm]
        d1_rows.append(
            f"<tr><td><code>{_esc(arm)}</code></td>"
            f"<td>{_fmt(dg['comp_mae'], 4)}</td><td>{_fmt(dg['mol_mae'], 4)}</td><td>{_fmt(dg['pearson_r'], 3)}</td>"
            f"<td>{_fmt(mp['comp_mae'], 2)}</td><td>{_fmt(mp['mol_mae'], 2)}</td><td>{_fmt(mp['pearson_r'], 3)}</td>"
            f"<td>{_fmt(d2['comp_brier'], 4)}</td><td>{_fmt(d2['balanced_accuracy_pct'], 2)}%</td></tr>"
        )

    d3_sb = summary["d3"]["w256"]["qwen_scoreboard"]
    d3_z = summary["d3"]["w256"]["zeronn_scoreboard"]
    d3_order = (
        "cav_live", "pauli_e7c_frozen", "frozen_unif", "cav_gamma_only", "cav_gamma_matched",
        "cav_mix_only", "cav_shadow", "cav_sham", "kta_static",
        "kridge_loocv_charge", "kridge_loocv_direct", "e7c_kridge_loocv_charge", "e7c_kridge_loocv_direct",
        "unscreened_profile", "sparse_live_2d", "sparse_fixed_2d",
        "static_kridge_full_g001", "static_kridge_full_g01", "static_kridge_full_g1", "static_kridge_full_g10",
        "static_nw_full", "spelling",
    )
    def _fmt_pct(v, digits=2):
        return "—" if v is None else f"{float(v):.{digits}f}%"

    d3_rows = []
    for arm in d3_order:
        if arm not in d3_sb:
            continue
        q = d3_sb[arm]
        z = d3_z.get(arm, {})
        d3_rows.append(
            f"<tr><td><code>{_esc(arm)}</code></td>"
            f"<td>{_fmt_pct(q['mol_top10_pct'], 2)}</td><td>{_fmt_pct(q['comp_top10_pct'], 2)}</td><td>{_fmt(q['mol_cos'], 4)}</td>"
            f"<td>{_fmt_pct(z.get('mol_top10_pct'), 2)}</td><td>{_fmt(z.get('mol_cos'), 4)}</td></tr>"
        )

    chan_svg = _render_channel_svg(summary["living_physics"])
    sw_svg = _render_switch_svg(summary["d1"]["switching"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>M3D-21 (cavity01) — Onsager Cavity Driven Living Pauli-Screened Lattice</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px 24px; margin-bottom: 18px; }}
  h1 {{ font-size: 21px; margin: 0 0 6px; }}
  h2 {{ font-size: 16px; margin: 0 0 12px; color: #1e293b; }}
  .meta {{ font-size: 12.5px; color: #475569; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.null {{ background: #f1f5f9; color: #475569; }}
  .badge.invalid {{ background: #fee2e2; color: #991b1b; }}
  .badge.tier {{ background: #fef3c7; color: #92400e; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }}
  .note {{ background: #f8fafc; border-left: 3px solid #64748b; padding: 10px 14px; font-size: 12px; color: #334155; margin-top: 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>M3D-21 (<code>cavity01</code>) — Onsager Cavity Driven Living Pauli-Screened Lattice</h1>
    <div class="meta">
      <span class="badge tier">{_esc(summary["evidence_tier"])}</span>
      &nbsp;|&nbsp; Gates passed: <strong>{summary["n_gates_passed"]}/5</strong> (Holm-5, α = {inf["alpha"]})
      &nbsp;|&nbsp; Paired flips: <code>{inf["flips"]}</code>, Bootstraps: <code>{inf["boot"]}</code>
      &nbsp;|&nbsp; D3 <code>n_eff = {_fmt(inf["d3_n_eff"], 2)}</code>
    </div>
    <div class="note">
      <strong>Inference &amp; epistemic qualifications:</strong>
      Fixed disjoint reference baths eliminate cross-fit overlap; finite-sample sign-flip validity assumes conditional component sign symmetry (else approximate conditional inference).
      D1 indirect records (218/334) can couple hydration and melting via vapor pressure/solubility (116-molecule direct+reserved sensitivity reported separately).
      D2 state labels are PubChem text annotations. D3 shares a 536-drug gallery across queries (<code>n_eff ≈ 29.6</code>).
      Onsager cavity free capital is identically half the negative normalized reference conditional PRESS of unpenalized-intercept multi-kernel ridge regression.
    </div>
  </div>

  <div class="card">
    <h2>1. Five Preregistered Holm-5 Confirmatory Decisions (IUT)</h2>
    <table>
      <thead><tr><th>Gate</th><th>Raw Sig (Pos)</th><th>Min Δ (worst comp)</th><th>Max Raw p</th><th>Holm-5 p</th><th>Verdict</th></tr></thead>
      <tbody>{"".join(gate_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>2. Living Chemical-Channel Specialization Across 5 Untouched Environments</h2>
    {chan_svg}
  </div>

  <div class="card">
    <h2>3. Non-Stationary Environmental Switching Trajectories (D1: dg ↔ mp)</h2>
    {sw_svg}
  </div>

  <div class="card">
    <h2>4. D1 (Hydration &amp; Melting Point) &amp; D2 (Solid/Liquid Phase) Fixed-Split Scoreboard</h2>
    <table>
      <thead>
        <tr>
          <th>Arm</th>
          <th>D1 dg Comp-MAE</th><th>D1 dg Mol-MAE</th><th>D1 dg r</th>
          <th>D1 mp Comp-MAE</th><th>D1 mp Mol-MAE</th><th>D1 mp r</th>
          <th>D2 Comp-Brier</th><th>D2 BalAcc</th>
        </tr>
      </thead>
      <tbody>{"".join(d1_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>5. D3 (499 → 536) Language Transfer Scoreboard (Rigid 256-D Primary)</h2>
    <table>
      <thead>
        <tr><th>Arm</th><th>Qwen Mol Top-10</th><th>Qwen Comp Top-10</th><th>Qwen Cos</th><th>ZeroNN Mol Top-10</th><th>ZeroNN Cos</th></tr>
      </thead>
      <tbody>{"".join(d3_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>6. Custody &amp; Formal Proof Receipts</h2>
    <div class="meta">
      Study commit: <code>{_esc(cust["study_git_rev"])}</code><br/>
      Pre-run bundle SHA-256: <code>{_esc(cust["pre_run_bundle_sha256"])}</code><br/>
      Lean 4 companion SHA-256: <code>{_esc(cust["lean_sha256"])}</code> (9 theorems, <code>0 sorry</code>, standard axioms only)<br/>
      Protocol SHA-256: <code>{_esc(cust["protocol_sha256"])}</code>
      &nbsp;|&nbsp; Unique verified inputs: <code>{cust["n_unique_inputs"]}</code>
      &nbsp;|&nbsp; Python <code>{_esc(cust["python"])}</code>, NumPy <code>{_esc(cust["numpy"])}</code>, SciPy <code>{_esc(cust["scipy"])}</code>, RDKit <code>{_esc(cust["rdkit"])}</code>
    </div>
  </div>
</div>
</body>
</html>
"""

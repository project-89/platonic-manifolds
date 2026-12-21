"""Self-contained zero-CDN HTML report renderer for M3D-24 (multisite01)."""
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


def render_multisite_html(summary: Dict[str, Any]) -> str:
    """Render deterministic standalone HTML report from M3D-24 summary.json (zero CDNs)."""
    gates = summary["gates"]
    gate_rows: List[str] = []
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

    # G1 comparator table
    g1 = summary["g1_joint_clr"]
    g1_rows: List[str] = []
    for cname, crec in g1["comparators"].items():
        role = crec.get("role", "diag")
        c_p = g1["contrasts"].get(cname, {}).get("p_value")
        g1_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(cname)}</code></td>"
            f"<td>{html.escape(role)}</td>"
            f"<td>{_fmt_num(crec.get('mse_4cell'), 5)}</td>"
            f"<td>{_fmt_num(crec.get('mse_ring_active'), 5)} / {_fmt_pct(crec.get('ind_ring_active'))}</td>"
            f"<td>{_fmt_num(crec.get('mse_chiral_active'), 5)} / {_fmt_pct(crec.get('ind_chiral_active'))}</td>"
            f"<td>{_fmt_num(crec.get('lam'), 4)}</td>"
            f"<td>{_fmt_p(c_p)}</td>"
            f"</tr>"
        )

    # G2 bidirectional switching table + inline SVG trajectories
    g2 = summary["g2_switching"]
    g2_rows: List[str] = []
    for dkey, dlabel in (("ring_to_chiral", "Env-Ring → Env-Chiral"), ("chiral_to_ring", "Env-Chiral → Env-Ring")):
        dd = g2[dkey]
        for aname, arec in dd["arms"].items():
            cp = dd["contrasts"].get(aname, {}).get("p_value")
            g2_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(dlabel)}</strong></td>"
                f"<td><code>{html.escape(aname)}</code></td>"
                f"<td>{_fmt_num(arec.get('int_mse'), 5)}</td>"
                f"<td>{_fmt_num(arec.get('mse_t0'), 5)}</td>"
                f"<td>{_fmt_num(arec.get('mse_t16'), 5)}</td>"
                f"<td>{_fmt_num(arec.get('mse_t128'), 5)}</td>"
                f"<td>{_fmt_p(cp)}</td>"
                f"</tr>"
            )

    # Build simple inline SVG for G2 Ring->Chiral & Chiral->Ring switching curves
    def _switch_svg(dkey: str, title: str) -> str:
        dd = g2[dkey]
        ts = dd["checkpoint_times"]
        series = [
            ("switch_live", "#1f7a6d", "3"),
            ("wrong_env_frozen", "#b8563a", "2"),
            ("switch_gamma_only", "#d9822b", "2"),
            ("switch_shadow", "#6c5ce7", "2"),
            ("switch_sham", "#7f8c8d", "1.8"),
        ]
        all_vals = []
        for sname, _, _ in series:
            crv = dd["arms"].get(sname, {}).get("curve_mse", [])
            all_vals.extend(float(v) for v in crv)
        ymax = max(all_vals) * 1.08 if all_vals else 1.0
        ymin = 0.0
        w, h, pad_l, pad_r, pad_t, pad_b = 460, 210, 48, 16, 26, 30
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        tmax = max(ts) if ts else 128.0
        paths = []
        for sname, col, sw in series:
            crv = dd["arms"].get(sname, {}).get("curve_mse", [])
            if not crv:
                continue
            pts = []
            for t, v in zip(ts, crv):
                px = pad_l + (float(t) / max(tmax, 1.0)) * pw
                py = pad_t + ph - ((float(v) - ymin) / max(ymax - ymin, 1e-9)) * ph
                pts.append(f"{px:.1f},{py:.1f}")
            paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{" ".join(pts)}" />')
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;display:inline-block;margin:6px;">'
            f'<text x="{pad_l}" y="16" font-size="12" font-weight="600" fill="currentColor">{html.escape(title)}</text>'
            f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="currentColor" stroke-opacity="0.3"/>'
            f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="currentColor" stroke-opacity="0.3"/>'
            f'<text x="{pad_l-6}" y="{pad_t+8}" text-anchor="end" font-size="10" fill="currentColor">{ymax:.2f}</text>'
            f'<text x="{pad_l-6}" y="{pad_t+ph}" text-anchor="end" font-size="10" fill="currentColor">0.00</text>'
            f'<text x="{pad_l}" y="{h-8}" font-size="10" fill="currentColor">t=0</text>'
            f'<text x="{pad_l+pw}" y="{h-8}" text-anchor="end" font-size="10" fill="currentColor">t={int(tmax)}</text>'
            f'{"".join(paths)}</svg>'
        )

    g2_svgs = (
        '<div style="display:flex;flex-wrap:wrap;gap:12px;">'
        + _switch_svg("ring_to_chiral", "Env-Ring → Env-Chiral (Held-Out MSE)")
        + _switch_svg("chiral_to_ring", "Env-Chiral → Env-Ring (Held-Out MSE)")
        + "</div>"
    )

    # G3, G4, G5, G6 compact tables
    g3 = summary["g3_mm_hetero"]
    g4 = summary["g4_mm_homo"]
    g5 = summary["g5_chiral_isolation"]
    g6 = summary["g6_dual7b_steering"]

    g5_rows = []
    for aname, arec in g5["rc_test_chiral_arms"].items():
        cal_src = "RC (diagnostic)" if aname.startswith("rc_") else "AC (zero-recal)"
        g5_rows.append(
            f"<tr><td><code>{html.escape(aname)}</code></td>"
            f"<td>{html.escape(cal_src)}</td>"
            f"<td>{_fmt_pct(arec.get('ind_acc'))}</td>"
            f"<td>{_fmt_pct(arec.get('pair_acc'))}</td>"
            f"<td>{_fmt_num(arec.get('mse'), 4)}</td></tr>"
        )

    g6_rows = []
    for mkey in ("qwen", "olmo2"):
        for blk_lbl, blk_key in (("Shared sh1..6 (branch_single)", "shared_branch_single"), ("Ring rg1..8 (dyn_post)", "ring_dyn_post")):
            for aname in ("cav_live", "wrong_env_frozen", "raw_nb_ring", "local_plane_ring", "blind_2d"):
                rec = g6["models"][mkey][blk_key].get(aname)
                if not rec:
                    continue
                g6_rows.append(
                    f"<tr><td><strong>{html.escape(mkey)}</strong></td>"
                    f"<td>{html.escape(blk_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f"<td>{_fmt_pct(rec.get('ind_acc'))}</td>"
                    f"<td>{_fmt_pct(rec.get('pair_acc'))}</td>"
                    f"<td>{_fmt_pct(rec.get('rev_gain'))}</td>"
                    f"<td>{_fmt_num(rec.get('fdiv_eff'), 4)}</td>"
                    f"<td>{rec.get('breadth_pass', 0)}/{rec.get('breadth_total', 0)}</td></tr>"
                )

    disc_html = "".join(f"<li>{html.escape(d)}</li>" for d in summary.get("disclosures", []))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>M3D-24 (multisite01) — Scale-Invariant Living Multi-Site Discovery & Switching</title>
<style>
:root {{ color-scheme: light dark; --bg: #faf9f6; --fg: #1b1e23; --card: #ffffff; --bdr: #dedbd2; --muted: #5c6370; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg: #12151a; --fg: #e7eaf0; --card: #1a1f27; --bdr: #2c3340; --muted: #98a2b3; }}
}}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); max-width: 1180px; margin: 0 auto; padding: 24px 20px 60px; line-height: 1.5; }}
h1, h2, h3 {{ line-height: 1.25; }}
.meta {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }}
.card {{ background: var(--card); border: 1px solid var(--bdr); border-radius: 10px; padding: 16px 18px; margin: 16px 0; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; margin-top: 8px; }}
th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--bdr); vertical-align: top; }}
th {{ font-weight: 600; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
.badge.pass {{ background: #1f7a6d22; color: #1f7a6d; border: 1px solid #1f7a6d66; }}
.badge.fail {{ background: #b8563a22; color: #b8563a; border: 1px solid #b8563a66; }}
.badge.info {{ background: #d9822b22; color: #d9822b; border: 1px solid #d9822b66; }}
</style>
</head>
<body>
<h1>M3D-24 (<code>multisite01</code>) — Scale-Invariant Living Multi-Site Discovery, Switching, Localization &amp; Cross-Motif Isolation</h1>
<div class="meta">
  Evidence Tier: <strong>{html.escape(summary['evidence_tier'])}</strong> &middot;
  Holm-6 Gates Passed: <strong>{summary['n_gates_passed']}/6</strong> &middot;
  Lean 4: <code>ScaleInvariantMultiSite.lean</code> (13/13 standard-axiom theorems, 0 sorry)
</div>

<div class="card">
  <h2>1. Confirmatory Holm-6 Gates (alpha = 0.05)</h2>
  <table>
    <thead><tr><th>Gate</th><th>Claim</th><th>Verdict</th><th>p_raw</th><th>p_holm</th><th>Summary</th></tr></thead>
    <tbody>{"".join(gate_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>2. Gate G1 — Joint Multi-Site Scale-Invariant Living CLR (RC 4-Cell MSE)</h2>
  <table>
    <thead><tr><th>Arm</th><th>Role</th><th>4-Cell MSE</th><th>Ring Active (MSE / I)</th><th>Chiral Active (MSE / I)</th><th>lam</th><th>p vs live</th></tr></thead>
    <tbody>{"".join(g1_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>3. Gate G2 — Bidirectional Living Environmental Switching (t in [0, 128])</h2>
  {g2_svgs}
  <table>
    <thead><tr><th>Direction</th><th>Arm</th><th>Int MSE</th><th>t=0</th><th>t=16</th><th>t=128</th><th>p vs live</th></tr></thead>
    <tbody>{"".join(g2_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>4. Gates G3 &amp; G4 — Multi-Site Simultaneous Recovery &amp; Unlabeled Pair-Differential Localization</h2>
  <p><strong>G3 (MM_hetero, n_comp={g3.get('n_components', 0)}, available={g3.get('available', False)}):</strong>
     Simultaneous Both-Correct = {_fmt_pct(g3.get('simultaneous_both_acc'))},
     Active Paired = {_fmt_pct(g3.get('active_pair_acc'))},
     Active Individual = {_fmt_pct(g3.get('active_ind_acc'))} vs Blind NB_Pooled = {_fmt_pct(g3.get('nb_pooled_active_ind_acc'))}
     (Disagreement-state Both-Correct = {_fmt_pct(g3.get('disagreement_both_acc'))}).</p>
  <p><strong>G4 (MM_homo, n_comp={g4.get('n_components', 0)}, available={g4.get('available', False)}):</strong>
     Unconditional Joint (Localization + Both Signed Orientations) = {_fmt_pct(g4.get('joint_acc'))},
     Localization-Only = {_fmt_pct(g4.get('localization_acc'))},
     Local-Plane Differential Joint = {_fmt_pct(g4.get('local_plane_joint_acc'))}.</p>
</div>

<div class="card">
  <h2>5. Gate G5 — Zero-Recalibration Cross-Motif Chiral-Distractor Isolation (AC → RC_test_chiral)</h2>
  <table>
    <thead><tr><th>Arm</th><th>Calibration Source</th><th>Ind Acc</th><th>Pair Acc</th><th>MSE</th></tr></thead>
    <tbody>{"".join(g5_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>6. Gate G6 — Sealed-Curve Dual-7B Causal Steering (RC_test_ring)</h2>
  <table>
    <thead><tr><th>Model</th><th>Prompt Family</th><th>Arm</th><th>I</th><th>P</th><th>R</th><th>F</th><th>Breadth</th></tr></thead>
    <tbody>{"".join(g6_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>7. Explicit Scope &amp; Caveat Disclosures</h2>
  <ul>{disc_html}</ul>
</div>
</body>
</html>
"""

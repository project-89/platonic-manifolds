"""M3D-20 View. Standalone zero-CDN static HTML/SVG summary report for pauli01."""

from html import escape


def _bar_svg(rows, max_val, unit="%", lower_better=False):
    label_w = 185
    right_pad = 58
    width = 660
    bar_w = width - label_w - right_pad
    row_h = 22
    top_y = 8
    height = top_y + len(rows) * row_h + 20
    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg" style="font-family:system-ui,sans-serif;font-size:11px">'
    ]
    for frac in (0.0, 0.5, 1.0):
        x = label_w + frac * bar_w
        lines.append(
            f'<line x1="{x:.1f}" y1="{top_y - 2}" x2="{x:.1f}" y2="{top_y + len(rows) * row_h - 4}" '
            f'stroke="#d0d7de" stroke-width="1" stroke-dasharray="{"2,2" if frac > 0 else ""}" />'
        )
        val_txt = f"{frac * max_val:.2f}{unit}" if unit.strip() != "%" else f"{frac * max_val:.0f}%"
        anchor = "start" if frac == 0 else ("end" if frac == 1 else "middle")
        lines.append(
            f'<text x="{x:.1f}" y="{top_y + len(rows) * row_h + 10}" text-anchor="{anchor}" '
            f'fill="#57606a" font-family="monospace" font-size="10">{escape(val_txt)}</text>'
        )
    palette = {
        "pauli": "#0969da",
        "live": "#1a7f37",
        "ctrl": "#8250df",
        "base": "#6e7781",
        "ridge": "#bf8700",
    }
    for i, (label, val, grp) in enumerate(rows):
        y = top_y + i * row_h
        w = max(2.0, min(bar_w, (val / max(max_val, 1e-12)) * bar_w))
        col = palette.get(grp, "#6e7781")
        fw = "700" if grp in ("pauli", "live") else "400"
        lines.append(
            f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end" fill="#24292f" font-weight="{fw}">'
            f'{escape(label)}</text>'
        )
        lines.append(
            f'<rect x="{label_w}" y="{y + 3}" width="{w:.1f}" height="13" rx="3" fill="{col}" opacity="0.88" />'
        )
        vtxt = f"{val:.3f}{unit}" if lower_better else f"{val:.2f}{unit}"
        lines.append(
            f'<text x="{label_w + w + 6:.1f}" y="{y + 13}" text-anchor="start" fill="#24292f" '
            f'font-family="monospace" font-size="10.5" font-weight="{fw}">{escape(vtxt)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def render_comparison_html(summary):
    """Render deterministic standalone zero-CDN HTML/SVG summary report."""
    dec = summary["decisions"]
    c1_10 = summary["c1"]["scores_10nn"]
    c1_lin = summary["c1"]["scores_linear"]
    c2_10 = summary["c2"]["scores_10nn"]
    c3_sc = summary["c3"]["scores"]
    pa_sc = summary.get("part_a_bridge") or {}

    gate_rows = []
    for gid in ("H1", "H2", "H3", "H4"):
        d = dec[gid]
        badge = "#1a7f37" if d["verdict"] == "PASS" else "#57606a"
        gate_rows.append(
            f"<tr><td><b>{gid}</b></td><td>{escape(d['cohort'])}</td><td>{escape(d['primary_arm'])}</td>"
            f"<td style='text-align:right;font-family:monospace'>{d['min_delta']:+.4f}</td>"
            f"<td style='text-align:right;font-family:monospace'>{d['min_ci_lo']:+.4f}</td>"
            f"<td style='text-align:right;font-family:monospace'>{d['p_raw']:.5f}</td>"
            f"<td style='text-align:right;font-family:monospace'>{d['p_holm4']:.4f}</td>"
            f"<td style='font-weight:700;color:{badge}'>{escape(d['verdict'])}</td></tr>"
        )

    c1_rows = [
        ("pauli_charge_g1 (10NN)", c1_10["pauli_charge_g1"]["comp_mae"], "pauli"),
        ("pauli_whitened (10NN)", c1_10["pauli_whitened"]["comp_mae"], "pauli"),
        ("pauli_sparse_g1 (10NN)", c1_10["pauli_sparse_g1"]["comp_mae"], "ctrl"),
        ("sparse_live_2d (10NN)", c1_10["sparse_live_2d"]["comp_mae"], "base"),
        ("raw_sim_10nn", c1_10["raw_sim_10nn"]["comp_mae"], "base"),
        ("unscreened_profile (10NN)", c1_10["unscreened_profile"]["comp_mae"], "base"),
        ("full_centered_eq (10NN)", c1_10["full_centered_equilibrium"]["comp_mae"], "base"),
        ("pauli_live_clr (linear)", c1_lin["pauli_live_clr"]["comp_mae"], "live"),
        ("pauli_frozen (linear)", c1_lin["pauli_frozen"]["comp_mae"], "ctrl"),
        ("static_kridge_g01", c1_lin["static_kridge_full_g01"]["comp_mae"], "ridge"),
    ]
    c1_chart = _bar_svg(c1_rows, max(val for _, val, _ in c1_rows) * 1.12, unit=" kcal", lower_better=True)

    c2_chart = _bar_svg([
        ("pauli_charge_g1 (10NN)", c2_10["pauli_charge_g1"]["macro_recall"], "pauli"),
        ("pauli_whitened (10NN)", c2_10["pauli_whitened"]["macro_recall"], "pauli"),
        ("pauli_live_clr (10NN)", c2_10["pauli_live_clr"]["macro_recall"], "live"),
        ("pauli_sparse_g1 (10NN)", c2_10["pauli_sparse_g1"]["macro_recall"], "ctrl"),
        ("sparse_live_2d (10NN)", c2_10["sparse_live_2d"]["macro_recall"], "base"),
        ("raw_sim_10nn", c2_10["raw_sim_10nn"]["macro_recall"], "base"),
        ("unscreened_profile", c2_10["unscreened_profile"]["macro_recall"], "base"),
        ("full_centered_eq", c2_10["full_centered_equilibrium"]["macro_recall"], "base"),
        ("static_kridge_g001", c2_10["static_kridge_full_g001"]["macro_recall"], "ridge"),
    ], max(v["macro_recall"] for v in c2_10.values()) * 1.12, unit="%")

    c3_chart = _bar_svg([
        ("pauli_charge_g1 (128D)", c3_sc["pauli_charge_g1"]["qwen_128_top10"], "pauli"),
        ("pauli_whitened (128D)", c3_sc["pauli_whitened"]["qwen_128_top10"], "pauli"),
        ("pauli_live_clr (128D)", c3_sc["pauli_live_clr"]["qwen_128_top10"], "live"),
        ("pauli_sparse_g1 (128D)", c3_sc["pauli_sparse_g1"]["qwen_128_top10"], "ctrl"),
        ("sparse_live_2d (128D)", c3_sc["sparse_live_2d"]["qwen_128_top10"], "base"),
        ("unscreened_profile (128D)", c3_sc["unscreened_profile"]["qwen_128_top10"], "base"),
        ("full_centered_eq (128D)", c3_sc["full_centered_equilibrium"]["qwen_128_top10"], "base"),
        ("static_kridge_g01", c3_sc["static_kridge_full_g01"]["qwen_128_top10"], "ridge"),
        ("static_kridge_g1", c3_sc["static_kridge_full_g1"]["qwen_128_top10"], "ridge"),
    ], max(v["qwen_128_top10"] for a, v in c3_sc.items() if a != "spelling") * 1.12, unit="%")

    pa_rows = []
    for arm in ("pauli_charge_g1", "pauli_charge_centered", "pauli_whitened", "pauli_whitened_centered",
                "pauli_sparse_g1", "pauli_live_clr", "pauli_frozen", "sparse_live_2d",
                "full_centered_equilibrium", "static_kridge_full_g001", "static_kridge_full_g01", "spelling"):
        if arm in pa_sc:
            s = pa_sc[arm]
            r768_txt = "—" if "r768_10nn" not in s else f"{s['r768_10nn']:.2f}%"
            pa_rows.append(
                f"<tr><td><code>{escape(arm)}</code></td>"
                f"<td style='text-align:right;font-family:monospace'>{r768_txt}</td>"
                f"<td style='text-align:right;font-family:monospace'>{s.get('qwen_top10', float('nan')):.2f}%</td>"
                f"<td style='text-align:right;font-family:monospace'>{s.get('zeronn_top10', float('nan')):.2f}%</td></tr>"
            )

    bundle = summary["custody"]["pre_run_bundle_sha256"]
    study_rev = summary["custody"]["study_git_rev"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>M3D-20 · Pauli-Screened Coherence Capital (pauli01)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color: #24292f; max-width: 960px; margin: 24px auto; padding: 0 16px; line-height: 1.5; }}
  h1, h2 {{ border-bottom: 1px solid #d0d7de; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 8px; text-align: left; }}
  th {{ background: #f6f8fa; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .meta {{ font-size: 12px; color: #57606a; background: #f6f8fa; padding: 10px 12px; border-radius: 6px; }}
</style>
</head>
<body>
<h1>M3D-20 · Pauli-Screened Coherence Capital &amp; Living Pauli-CLR (<code>pauli01</code>)</h1>
<div class="meta">
  <b>Holm-4 Passed:</b> {summary['n_passed_holm4']} / 4 &nbsp;|&nbsp;
  <b>Study Git Rev:</b> <code>{escape(study_rev)}</code> &nbsp;|&nbsp;
  <b>Pre-Run Bundle SHA-256:</b> <code>{escape(bundle)}</code><br />
  <b>Inference &amp; Provenance Qualifications:</b> C1 (H1, H4) uses a fixed disjoint FreeSolv reference bath (exact sign-flip only under paired component sign-symmetry; otherwise approximate conditional inference). C2 (H2) and C3 (H3) use 5-fold cross-fitting (approximate conditional cross-fit inference). All three cohorts are pairwise disjoint and unseen in M3D-01..M3D-19; 250/430 C3 rows reuse archived <code>molecular_2d_contrasts</code> Qwen2.5-7B/ZeroNN targets.
</div>

<h2>1. Four Preregistered Holm-Bonferroni Primary Decisions (α = 0.05)</h2>
<table>
  <thead><tr><th>Gate</th><th>Cohort</th><th>Primary Arm</th><th>Min Δ</th><th>Min 95% CI Low</th><th>Raw p</th><th>Holm-4 p</th><th>Verdict</th></tr></thead>
  <tbody>{''.join(gate_rows)}</tbody>
</table>

<h2>2. C1 · Experimental Hydration Free Energy Transfer (338 FreeSolv → 234 External, Comp-Balanced MAE ↓)</h2>
{c1_chart}

<h2>3. C2 · Untouched ChEMBL Phase-4 ATC-1 Pharmacology (n=228, 13 Classes, Macro Recall ↑)</h2>
{c2_chart}

<h2>4. C3 · Untouched Contrasts Qwen2.5-7B Retrieval (n=430, Rigid 128D, Top-10 ↑)</h2>
{c3_chart}

<h2>5. Historical Part A Bridge (1,011 FDA Drugs, 15 Splits · Exploratory)</h2>
<table>
  <thead><tr><th>Arm</th><th>R768 Macro Recall</th><th>Qwen Top-10</th><th>ZeroNN Top-10</th></tr></thead>
  <tbody>{''.join(pa_rows)}</tbody>
</table>
</body>
</html>
"""

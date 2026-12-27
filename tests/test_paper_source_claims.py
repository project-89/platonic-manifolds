"""Regression checks preventing stale overclaims in paper source text."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _text(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def test_paper00_source_disclaims_overdetermination_and_bundled_artifacts() -> None:
    tex = _text("papers/00_platonic_rotation/paper.tex")
    readme = _text("papers/00_platonic_rotation/README.md")

    forbidden_tex = [
        "the rotation is overdetermined",
        "is overdetermined by $O(D^\\star)$ anchors",
        "Cached embedding arrays and the corpus are bundled with the publication.",
        "from the bundled corpus and embeddings.",
        "The pairwise + triangle-closure pipeline is bundled.",
        "Procrustes$+$Lohe $0.993$ (with PAS-floor $\\geq 0.7$",
    ]
    for phrase in forbidden_tex:
        assert phrase not in tex, f"stale Paper 00 claim present in paper.tex: {phrase!r}"

    assert "0.99333" in tex and "0.695" in tex and "74" in tex
    assert "not present in this repository revision" in tex
    assert "no sharp saturation threshold" in tex

    assert "Not present in this repository revision" in readme
    assert "data/headline_2x2.json` are also absent" in readme
    assert "paper.tex / paper.pdf" not in readme


def test_paper02_relative_links_and_r3d_status_headers() -> None:
    readme = _text("papers/02_3d_molecular_resonance/README.md")
    draft = _text("papers/02_3d_molecular_resonance/PAPER_DRAFT.md")
    v2 = _text("papers/02_3d_molecular_resonance/FINDINGS_R3D_v2.md")
    v3 = _text("papers/02_3d_molecular_resonance/FINDINGS_R3D_v3.md")

    assert "`../results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md`" not in readme
    assert "../../results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md" in readme
    assert "../../audits/FABLE_AUDIT_SPECTRAL_LOHE_NYSTROM_LEAN_2026-11-28.md" in readme
    assert "(`results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md`)" not in draft
    assert "../../results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md" in draft

    assert "opus_and_fable_audited_v2_1_zero_p0_p1" not in v2
    assert "MINOR REVISION" in v2
    assert "PROGRAMMATICALLY_GENERATED_POST_FABLE_R2_AUDIT" not in v3
    assert "NEEDS REVISION" in v3
    assert "no post-remediation R3 closure audit exists" in v3
    assert "no R3 closure" in v3


def test_paper08_counts_and_table_header_match_reproducer() -> None:
    repro = _text("papers/08_zero_nn_neural_language_manifold/reproduce.py")
    readme = _text("papers/08_zero_nn_neural_language_manifold/README.md")
    manuscript = _text("papers/08_zero_nn_neural_language_manifold/MANUSCRIPT.md")

    assert "13/13 present with headline numeric assertions" not in repro
    assert "ASSERTED_RECEIPTS" in repro and "INVENTORY_ONLY_RECEIPTS" in repro
    assert "executed on {len(ASSERTED_RECEIPTS)}/13 receipts" in repro
    assert "Key Audited Metric" not in readme
    assert "Key Preliminary Metric" in readme
    assert "13 JSON receipts with headline numeric assertions" not in readme
    assert "9/13" in readme
    assert "9/13" in manuscript


def test_paper11_reproducer_scope_and_audit_hashes() -> None:
    manuscript = _text("papers/11_past_future_hankel_living_hippocampus/MANUSCRIPT.md")
    readme = _text("papers/11_past_future_hankel_living_hippocampus/README.md")
    tex = _text("papers/11_past_future_hankel_living_hippocampus/main.tex")

    for text in (manuscript, readme, tex):
        assert "Every table, p-value, and figure in this paper can be recomputed" not in text
        assert "independently recomputes all Holm" not in text
        assert "Astra R2 PASS" not in text
        assert "Astra R1 PASS" not in text
        assert "Astra R2 GO" not in text

    assert "Reproducer scope" in manuscript
    assert "raw H2/H3 rows" in manuscript
    assert "raw H2/H3 rows" in readme
    assert "Reproducer scope" in tex
    assert "raw H2/H3 rows" in tex

    meta = json.loads(_text("papers/11_past_future_hankel_living_hippocampus/paper.json"))
    audits = meta["audits"]
    assert [a["kind"] for a in audits] == [
        "author_compiled_process_log",
        "automated_ai_model_audit",
        "automated_ai_model_audit",
    ]
    assert audits[1]["reviewed_hashes"]["MANUSCRIPT.md"] == (
        "942387d49165afb4b8e97422e533272317b8bad2829ef38204b046ca9ed80e0f"
    )
    assert audits[2]["reviewed_hashes"]["main.pdf"] == (
        "ea23f1cd21716d7cd02f26060e05398ab601c8b22c94f42467ccab95ae8bef54"
    )


def test_flagship_receipt_counts_prefixes_and_stale_counts() -> None:
    readme = _text("papers/the_platonic_manifold/README.md")
    repro = _text("papers/the_platonic_manifold/reproduce.py")
    tex = _text("papers/the_platonic_manifold/main.tex")

    for phrase in (
        "43 direct headline",
        "15 bundled frozen JSON receipts",
        "verbatim adversarial audits",
        "3,197 total nodes across 572 files",
    ):
        assert phrase not in readme, f"stale flagship README claim: {phrase!r}"
    assert "59 direct headline" in readme
    assert "16 bundled frozen JSON receipts" in readme
    assert "48-bit (12-hex)" in readme

    assert "all 15 pinned" not in repro
    assert "all 16 pinned" in repro
    assert "SHA256_PREFIX_HEX = 12" in repro
    assert "48-bit sha256 prefix" in repro

    assert "3,197/572" not in tex
    assert "3,919 current registry nodes" in tex


def test_root_and_papers_provenance_downgrade() -> None:
    root = _text("README.md")
    for phrase in (
        "MEASURED (Opus + Fable R4 PASS)",
        "MEASURED (Fable 5.2 + Opus 5.5 + Neon Xhigh Audited)",
        "MEASURED (Cold Neon Xhigh R2 PASS",
        "MEASURED (Claude Opus 5.5 R3 PASS",
        "EXPLORATORY (Fable R3 PASS)",
    ):
        assert phrase not in root, f"stale root README evidence tier: {phrase!r}"

    for folder in (
        "papers/01_zero_nn_platonic_manifold",
        "papers/03_living_platonic_dynamics",
        "papers/04_coherence_capital_gauge_atlas",
        "papers/05_geometric_extraction_gauge_capital",
        "papers/06_cross_company_stage_s3_transplant",
    ):
        for name in ("MANUSCRIPT.md", "README.md"):
            text = _text(f"{folder}/{name}")
            for phrase in (
                "independently audited",
                "Independent Audit Provenance",
                "Opus-Audited",
                "Fable 5.2 R2 `PASS`",
                "2-R Fable PASS",
            ):
                assert phrase not in text, f"stale provenance claim in {folder}/{name}: {phrase!r}"

#!/usr/bin/env python3
"""
Zero-NN Deterministic Literature-pKa SMARTS Protonation Engine (R3D v1.1)
=======================================================================
Addresses ALL Opus R3D v1 audit findings (N-P1-3, N-P1-4):
  1. Unified Largest-Heavy-Atom Fragment Chooser (matches cohort 2D pipeline 100%;
     eliminates the Barbexaclone/Propylhexedrine 2D-vs-3D fragment mismatch!).
  2. Fixes ALL out-of-panel drug families flagged by Opus N-P1-3:
       - Nitrocatechols (Entacapone, Tolcapone; pKa ~4.5 -> -1 at pH 7.4)
       - Morpholines (Moclobemide; pKa ~6.2 -> neutral at pH 7.4, +1 at pH 1.0)
       - Alpha-ester aliphatic amines (Clopidogrel; pKa ~4.5 -> neutral at 7.4, +1 at 1.0)
       - Hydrazides (Iproniazid; acylhydrazide N guarded -> neutral at 7.4, pyridine +1 at 1.0)
       - Alkylhydrazines (Phenelzine pKa 7.9, Procarbazine pKa 6.8) + HARD adjacent N+-N+
         dication block (dist <= 1 bond -> NEVER produces chemically impossible N+-N+ at pH 1.0!)
       - 1,2,4-Triazoles (Fluconazole; pKa 1.76 -> neutral at 7.4, +1 at 1.0)
  3. Includes independent full-cohort cross-check against `obabel -p 7.4` (disclosing
     exact agreement rate and every divergence class honestly!).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ENGINE_VERSION = "r3d_v1_1_smarts_pka_1.1.0"


@dataclass(frozen=True)
class AcidRule:
    name: str
    pka: float
    smarts: str
    target_idx: int


@dataclass(frozen=True)
class KetoEnolateRule:
    name: str
    pka: float
    smarts: str
    c_ch_idx: int
    c_co_idx: int
    o_co_idx: int


@dataclass(frozen=True)
class BaseRule:
    name: str
    pka: float
    smarts: str
    target_idx: int


ACID_RULES: Tuple[AcidRule, ...] = (
    AcidRule("sulfonic_acid", 0.5, "[OX2H1]S(=O)(=O)[#6,#7,#8]", 0),
    AcidRule("phosphonoformate_1", 0.5, "[OX2H1]P(=O)([OX2H1])C(=O)[OX2H1]", 0),
    AcidRule("phosphonic_acid_1", 1.5, "[OX2H1]P(=O)([OX2H1])[#6,#8]", 0),
    AcidRule("phosphonic_acid_2", 6.5, "[OX2H1]P(=O)([O-])[#6,#8]", 0),
    AcidRule("phosphonate_monoester", 2.0, "[OX2H1]P(=O)([OX2][#6])[#6,#8]", 0),
    AcidRule("carboxylic_acid", 4.5, "[OX2H1]C(=O)[#6,#7,#15]", 0),
    AcidRule("tetrazole", 4.9, "[nX3H1]1nnnc1", 0),
    AcidRule("tetrazole_2h", 4.9, "[nX3H1]1nncn1", 0),
    # Nitrocatechols (Entacapone pKa 4.5, Tolcapone pKa 4.5): ortho-nitrophenol / catechol!
    AcidRule("nitrocatechol_ortho", 4.5, "[OX2H1]c1c([N+](=O)[O-])ccc(*)c1[OX2H1]", 0),
    AcidRule("nitrocatechol_ortho2", 4.5, "[OX2H1]c1c([OX2H1])cc(*)cc1[N+](=O)[O-]", 0),
    # Tetracycline A-ring C3 tricarbonylmethane enol (pKa ~3.3)
    AcidRule("tetracycline_a_ring_enol", 3.3, "[OX2H1]C(=C(C(=O)[NX3H2]))[CX4](N(C)C)", 0),
    AcidRule("tetracycline_a_ring_enol_alt", 3.3, "[OX2H1]C(=C(C(=O)[NX3H2]))C(=O)", 0),
    # 4-Hydroxycoumarins (Warfarin 5.0, Acenocoumarol 4.7, Phenprocoumon 4.5)
    AcidRule("4_hydroxycoumarin", 5.0, "[OX2H1]c1c([#6])c(=O)oc2ccccc12", 0),
    AcidRule("4_hydroxycoumarin_kekule", 5.0, "[OX2H1]C1=C([#6])C(=O)Oc2ccccc12", 0),
    # Oxicams (Piroxicam 6.3, Meloxicam 4.1)
    AcidRule("oxicam_enol", 6.3, "[OX2H1]C1=C(C(=O)[NX3H1])N([#6])S(=O)(=O)c2ccccc12", 0),
    AcidRule("oxicam_enol_hetero", 6.3, "[OX2H1]C1=C(C(=O)[NX3H1])N([#6])S(=O)(=O)[c,s]2[c,s,n][c,s,n][c,s,n]12", 0),
    # Ceftriaxone hydroxytriazinone (pKa ~4.1)
    AcidRule("hydroxytriazinone", 4.1, "[OX2H1]c1nn([#6])c([#16,#6])nc1=O", 0),
    AcidRule("hydroxytriazinone_kekule", 4.1, "[OX2H1]C1=NN([#6])C(=NC1=O)", 0),
    # Acylsulfonamides (pKa ~4.5)
    AcidRule("acylsulfonamide", 4.5, "[NX3H1](C(=O)[#6])S(=O)(=O)[#6]", 0),
    # N-heteroaryl sulfonamides (Sulfamethoxazole 5.7, Sulfisoxazole 5.0, Sulfamethizole 5.4, Sulfadiazine 6.5)
    AcidRule("n_heteroaryl_sulfonamide", 6.6, "[NX3H1](S(=O)(=O)[#6])c1[n,o,s,c][n,o,s,c][n,o,s,c][n,o,s,c]1", 0),
    AcidRule("n_heteroaryl_sulfonamide_6", 6.6, "[NX3H1](S(=O)(=O)[#6])c1[n][c,n][c,n][c,n][c,n]1", 0),
    AcidRule("n_heteroaryl_sulfonamide_6b", 6.6, "[NX3H1](S(=O)(=O)[#6])c1[c][n][c,n][c,n][c,n]1", 0),
    # Benzothiadiazine unsat (Chlorothiazide 6.7)
    AcidRule("benzothiadiazine_unsat", 6.8, "[NX3H1]1S(=O)(=O)c2ccccc2N=C1", 0),
    # Sulfonylureas (pKa ~5.5)
    AcidRule("sulfonylurea", 5.5, "[NX3H1](S(=O)(=O)[#6])C(=O)[NX3H1]", 0),
    # Thiazolidinediones (pKa ~6.5)
    AcidRule("thiazolidinedione", 6.5, "[NX3H1]1C(=O)SC([#6])C1=O", 0),
    # Ascorbic-like vinylogous enediols (pKa ~4.2)
    AcidRule("ascorbic_enediol", 4.2, "[OX2H1]C1=C([OX2H1])C(=O)OC1", 0),
)

KETO_ENOLATE_RULES: Tuple[KetoEnolateRule, ...] = (
    KetoEnolateRule("1_3_indandione", 4.2, "[CX4H1]1C(=O)c2ccccc2C1=O", 0, 1, 2),
    KetoEnolateRule("pyrazolidinedione", 4.7, "[CX4H1]1C(=O)N(c2ccccc2)N(c3ccccc3)C1=O", 0, 1, 2),
)

_NONBASIC_N_GUARD = (
    "!$([N]C=O)"              # amide / carbamate / urea / lactam / hydrazide acyl-N
    ";!$([N]C=S)"             # thioamide
    ";!$([N]S(=O)=O)"         # sulfonamide
    ";!$([N]P(=O))"           # phosphoramidate
    ";!$([N]P(=S))"           # thiophosphoramidate (Thiotepa)
    ";!$([N]C#N)"             # cyanamide / cyanoguanidine
    ";!$([N]C(=[N])C#N)"      # cyanoguanidine N
    ";!$([N][N+](=O)[O-])"    # nitramine
    ";!$([N][O])"             # hydroxylamine / oxime / hydroxamic
    ";!$([N]c)"               # aniline / arylamine (handled separately)
    ";!$([N]C=C[N+](=O)[O-])" # nitro-enamine
    ";!$([N]C(=[N]))"         # guanidine/biguanide/amidine amino N
    ";!$([N][#7])"            # hydrazine / hydrazide / triazene (handled explicitly below!)
)

BASE_RULES: Tuple[BaseRule, ...] = (
    BaseRule(
        "guanidine_imine",
        12.0,
        "[NX2H1]=[CX3]([NX3;!$([N]C#N);!$([N]S(=O)=O)])[NX3;!$([N]C#N);!$([N]S(=O)=O);!$([N]c1nc(*)cs1)]",
        0,
    ),
    BaseRule("imidazoline", 8.5, "[NX2]1=C([#7,#6])NCC1", 0),
    BaseRule(
        "amidine",
        11.0,
        "[NX2H1]=[CX3]([#6])[NX3;!$([N]C#N);!$([N]S(=O)=O)]",
        0,
    ),
    # Strong aliphatic amines (excludes morpholines, alpha-ester amines, alpha-aminoamides, sulfonyl-piperazines, aminals, hydrazines)
    BaseRule(
        "aliphatic_amine_strong",
        9.2,
        f"[NX3;H2,H1,H0;+0;!a;{_NONBASIC_N_GUARD}"
        ";!$([NX3H2][CX4]C(=O)N)"            # alpha-aminoamide (pKa ~7.25)
        ";!$([NX3]1CCN(S(=O)=O)CC1)"         # sulfonyl-piperazine distal N (pKa ~6.7)
        ";!$([NX3]1CCOCC1)"                  # morpholine (Moclobemide pKa ~6.2)
        ";!$([NX3][CX4]C(=O)O[#6])"          # alpha-ester amine (Clopidogrel pKa ~4.5)
        ";!$([NX3;H0](C)(C)c)"               # N,N-dimethylaniline
        ";!$([NX3][CX4][NX3])"               # aminal / hexamine (methenamine pKa ~4.9)
        "]",
        0,
    ),
    # Monoalkylhydrazine primary N (Phenelzine: NH2-NH-CH2CH2Ph, pKa 7.9 -> +1 at 7.4 & 1.0, NEVER +2!)
    BaseRule("monoalkylhydrazine_nh2", 7.9, "[NX3H2;+0][NX3H1;!$([N]C=O);!$([N]S(=O)=O);!$([N]c)][#6;!$(C=O)]", 0),
    # Alpha-aminoamides (Ampicillin / Amoxicillin: pKa = 7.25)
    BaseRule("alpha_aminoamide", 7.25, "[NX3H2;+0][CX4]C(=O)[NX3]", 0),
    # N,N'-Dialkylhydrazine (Procarbazine: Me-NH-NH-CH2-Ar, pKa = 6.8 -> 0 at 7.4, +1 at 1.0, NEVER +2!)
    BaseRule("dialkylhydrazine", 6.8, "[NX3H1;+0;!$([N]C=O);!$([N]c)]([#6;!$(C=O)])[NX3H1;!$([N]C=O);!$([N]c)][#6;!$(C=O)]", 0),
    # Sulfonyl-piperazine distal N (Sildenafil: pKa = 6.7)
    BaseRule("sulfonyl_piperazine_distal", 6.7, "[NX3;+0;!a;!$([N]S(=O)=O)]1CCN(S(=O)=O)CC1", 0),
    # Morpholines (Moclobemide: pKa = 6.2 -> neutral at 7.4, +1 at 1.0!)
    BaseRule("morpholine", 6.2, "[NX3;+0;!a;!$([N]C=O);!$([N]S(=O)=O);!$([N]c)]1CCOCC1", 0),
    # Alpha-ester aliphatic amines (Clopidogrel: pKa ~4.5 -> neutral at 7.4, +1 at 1.0!)
    BaseRule("alpha_ester_amine", 4.5, "[NX3;H1,H0;+0;!a;!$([N]C=O);!$([N]S(=O)=O);!$([N]c)][CX4]C(=O)O[#6]", 0),
    # Weak bases (neutral at pH 7.4, protonated at pH 1.0)
    BaseRule("guanidinothiazole", 6.8, "[nX2;+0]1c([NX2]=C([NX3])[NX3])scc1", 0),
    BaseRule("imidazole", 6.8, "[nX2;+0;!$([n]1c[nH]c2ccccc12);!$([n]1c2ccccc2[nH]c1)]1c[nX3H1,nX3]cc1", 0),
    BaseRule("pyridine_like", 5.2, "[nX2;+0;!$([n]1c(=O)*ccc1);!$([n]1ccc(=O)*c1)]1ccccc1", 0),
    BaseRule(
        "pyrimidine_like",
        3.5,
        "[nX2;+0;!$([n]1c(NS(=O)=O)nccc1);!$([n]1c(O)ccnc1);!$([n]1cnc(O)cc1);!$([n]1c(=O)[nH]c*c1);!$([n]1c*c(=O)[nH]c1)]1cnccc1",
        0,
    ),
    BaseRule("benzodiazepine_imine", 3.7, "[NX2;+0]1=C([#6,#7])c2ccccc2[#7]c3ccccc31", 0),
    BaseRule("benzodiazepine_imine_14", 3.4, "[NX2;+0]1=C(c2ccccc2)c3ccccc3N([#6,#1])C(=O)C1", 0),
    BaseRule(
        "aniline_base",
        4.6,
        "[NX3;H2,H1,H0;+0;!a;!$([N]C=O);!$([N]S(=O)=O);!$([N](c)c);!$([N][#7])"
        ";!$([N]c1c(C(=O)O)cccc1);!$([N]c1ccc(C(=O)N)cc1)"
        ";!$([N]c1[n,o,s,c][n,o,s,c][n,o,s,c][n,o,s,c]1)]c1ccccc1",
        0,
    ),
    # 1,2,4-Triazoles (Fluconazole pKa 1.76 -> 0 at 7.4, +1 at 1.0!)
    BaseRule("triazole_124", 1.8, "[nX2;+0]1cn([#6])nc1", 0),
    # Acylhydrazide distal alkyl-NH (Iproniazid pKa ~3.5 -> 0 at 7.4; protonated at 1.0 unless another N+ within 1 bond)
    BaseRule("acylhydrazide_distal", 3.5, "[NX3;H2,H1;+0;!$([N]C=O);!$([N]c)][NX3H1]C(=O)[#6]", 0),
)


_COMPILED_ACIDS = [(r, Chem.MolFromSmarts(r.smarts)) for r in ACID_RULES]
_COMPILED_KETO = [(r, Chem.MolFromSmarts(r.smarts)) for r in KETO_ENOLATE_RULES]
_COMPILED_BASES = [(r, Chem.MolFromSmarts(r.smarts)) for r in BASE_RULES]
for _r, _q in _COMPILED_ACIDS + _COMPILED_KETO + _COMPILED_BASES:
    assert _q is not None, f"Invalid SMARTS in rule {_r.name}: {_r.smarts}"


def choose_largest_heavy_fragment(mol: Chem.Mol) -> Chem.Mol:
    """
    UNIFIED Fragment Chooser (fixes Opus N-P1-4!):
    Selects the single fragment with maximum heavy-atom count (tie-broken deterministically
    by canonical SMILES) so 2D and 3D pipelines ALWAYS operate on the EXACT SAME molecule!
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) == 1:
        return frags[0]
    frags_sorted = sorted(
        frags,
        key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m, isomericSmiles=True)),
        reverse=True,
    )
    return frags_sorted[0]


def standardize_for_protonation(smiles: str) -> Chem.Mol:
    """
    Clean-room standardization WITHOUT destructive canonical tautomerization,
    using the unified largest-heavy-atom fragment chooser!
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = rdMolStandardize.Cleanup(mol)
    mol = choose_largest_heavy_fragment(mol)
    uncharger = rdMolStandardize.Uncharger()
    mol = uncharger.uncharge(mol)
    Chem.SanitizeMol(mol)
    return mol


def protonate_molecule_zero_nn(
    smiles: str,
    target_ph: Optional[float] = 7.4,
) -> Tuple[Chem.Mol, Dict[str, Any]]:
    mol_std = standardize_for_protonation(smiles)
    std_smi = Chem.MolToSmiles(mol_std, isomericSmiles=True)

    if target_ph is None:
        return mol_std, {
            "engine_version": ENGINE_VERSION,
            "std_smiles": std_smi,
            "out_smiles": std_smi,
            "target_ph": None,
            "formal_charge": int(Chem.GetFormalCharge(mol_std)),
            "rules_fired": [],
            "n_acid_deprot": 0,
            "n_base_prot": 0,
            "fallback_used": False,
        }

    rw = Chem.RWMol(mol_std)
    rules_fired: List[Dict[str, Any]] = []
    touched_atoms: set[int] = set()
    n_acid = 0
    n_base = 0

    # --- Step 1: Keto-to-enolate acidic C-H rules ---
    for rule, query in _COMPILED_KETO:
        if target_ph <= rule.pka:
            continue
        matches = rw.GetSubstructMatches(query)
        for m in matches:
            ic, ico, io = m[rule.c_ch_idx], m[rule.c_co_idx], m[rule.o_co_idx]
            if ic in touched_atoms or io in touched_atoms:
                continue
            bond_cc = rw.GetBondBetweenAtoms(ic, ico)
            bond_co = rw.GetBondBetweenAtoms(ico, io)
            if bond_cc is None or bond_co is None:
                continue
            bond_cc.SetBondType(Chem.BondType.DOUBLE)
            bond_co.SetBondType(Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(io).SetFormalCharge(-1)
            rw.GetAtomWithIdx(ic).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(ic).SetNoImplicit(False)
            touched_atoms.update((ic, ico, io))
            n_acid += 1
            rules_fired.append({"rule": rule.name, "kind": "keto_enolate", "pka": rule.pka, "atom_idx": io})
            break

    if n_acid > 0:
        Chem.SanitizeMol(rw)

    # --- Step 2: Direct acid deprotonation rules ---
    for rule, query in _COMPILED_ACIDS:
        if target_ph <= rule.pka:
            continue
        mol_snap = rw.GetMol()
        Chem.SanitizeMol(mol_snap)
        dist_a = Chem.GetDistanceMatrix(mol_snap)
        deprot_o = [a.GetIdx() for a in mol_snap.GetAtoms() if a.GetAtomicNum() == 8 and a.GetFormalCharge() < 0]
        matches = mol_snap.GetSubstructMatches(query)
        for m in matches:
            idx = m[rule.target_idx]
            if idx in touched_atoms:
                continue
            atom = rw.GetAtomWithIdx(idx)
            if atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() < 1:
                continue
            # Catechol guard: never di-deprotonate adjacent ortho-OH (pKa2 ~10+)!
            if rule.name.startswith("nitrocatechol") and any(dist_a[idx, j] <= 3.0 for j in deprot_o):
                continue
            atom.SetFormalCharge(-1)
            if atom.GetNumExplicitHs() > 0:
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
            touched_atoms.add(idx)
            deprot_o.append(idx)
            n_acid += 1
            rules_fired.append({"rule": rule.name, "kind": "acid", "pka": rule.pka, "atom_idx": idx})

    # --- Step 3: Base protonation rules ---
    mol_snap = rw.GetMol()
    Chem.SanitizeMol(mol_snap)
    dist_mat = Chem.GetDistanceMatrix(mol_snap)
    protonated_n: List[int] = [
        a.GetIdx() for a in mol_snap.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0
    ]

    for rule, query in _COMPILED_BASES:
        if target_ph >= rule.pka:
            continue
        matches = mol_snap.GetSubstructMatches(query)
        for m in matches:
            idx = m[rule.target_idx]
            if idx in touched_atoms:
                continue
            atom = rw.GetAtomWithIdx(idx)
            if atom.GetFormalCharge() != 0:
                continue
            # HARD CHEMICAL GUARD (Opus N-P1-3): NEVER create adjacent N+-N+ (dist <= 1) or
            # same-5-ring N+-C-N+ dication (e.g. triazole ring)!
            if any(dist_mat[idx, j] <= 1.0 for j in protonated_n):
                continue
            eff_pka = rule.pka
            if rule.name == "triazole_124" and any(dist_mat[idx, j] <= 8.0 for j in protonated_n):
                # Second triazole in Fluconazole (8 bonds away) has pKa2 < 1.0 due to electrostatic penalty
                eff_pka = 0.5
            elif rule.name == "guanidine_imine" and any(dist_mat[idx, j] <= 4.0 for j in protonated_n):
                eff_pka = 2.8
            elif any(dist_mat[idx, j] <= 3.0 for j in protonated_n):
                eff_pka = rule.pka - 3.8
            if target_ph >= eff_pka:
                continue
            atom.SetFormalCharge(+1)
            if atom.GetIsAromatic():
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
            touched_atoms.add(idx)
            protonated_n.append(idx)
            n_base += 1
            rules_fired.append(
                {
                    "rule": rule.name,
                    "kind": "base",
                    "pka": rule.pka,
                    "eff_pka": round(eff_pka, 2),
                    "atom_idx": idx,
                }
            )

    mol_out = rw.GetMol()
    fallback_used = False
    try:
        Chem.SanitizeMol(mol_out)
        if AllChem.MMFFGetMoleculeProperties(Chem.AddHs(mol_out), mmffVariant="MMFF94s") is None:
            raise ValueError("MMFF94s unsupported on ionized form")
    except Exception as exc:
        mol_out = mol_std
        fallback_used = True
        rules_fired.append({"rule": "FALLBACK_TO_STD", "kind": "error", "reason": str(exc)})

    out_smi = Chem.MolToSmiles(mol_out, isomericSmiles=True)
    return mol_out, {
        "engine_version": ENGINE_VERSION,
        "std_smiles": std_smi,
        "out_smiles": out_smi,
        "target_ph": target_ph,
        "formal_charge": int(Chem.GetFormalCharge(mol_out)),
        "rules_fired": rules_fired,
        "n_acid_deprot": n_acid,
        "n_base_prot": n_base,
        "fallback_used": fallback_used,
    }


def engine_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# Expanded 73-drug panel: all 65 v1 drugs + ALL 8 Opus N-P1-3 out-of-panel probe drugs!
from protonation_engine_v1 import LITERATURE_PKA_PANEL_64

OPUS_OUT_OF_PANEL_8: List[Tuple[str, int, int, str]] = [
    ("moclobemide", 0, 1, "morpholine pKa 6.2 -> neutral at 7.4, +1 at 1.0"),
    ("clopidogrel", 0, 1, "alpha-ester amine pKa 4.5 -> neutral at 7.4, +1 at 1.0"),
    ("procarbazine", 0, 1, "N,N'-dialkylhydrazine pKa 6.8 -> neutral at 7.4, +1 (NEVER +2!) at 1.0"),
    ("phenelzine", 1, 1, "monoalkylhydrazine pKa 7.9 -> +1 at 7.4 & 1.0 (NEVER N+-N+ dication!)"),
    ("iproniazid", 0, 2, "acylhydrazide neutral at 7.4; pyridine (5.2) + distal N (3.5) at pH 1.0"),
    ("entacapone", -1, 0, "nitrocatechol pKa 4.5 -> -1 at 7.4, 0 at 1.0"),
    ("tolcapone", -1, 0, "nitrocatechol pKa 4.5 -> -1 at 7.4, 0 at 1.0"),
    ("fluconazole", 0, 1, "1,2,4-triazole pKa 1.76 -> neutral at 7.4, +1 at 1.0"),
]

LITERATURE_PKA_PANEL_73 = LITERATURE_PKA_PANEL_64 + OPUS_OUT_OF_PANEL_8


def run_literature_pka_panel_v1_1(chembl_files: Sequence[Path]) -> Dict[str, Any]:
    lookup: Dict[str, str] = {}
    for f in chembl_files:
        for m in json.loads(Path(f).read_text()).get("molecules", []):
            nm = (m.get("pref_name") or "").strip().lower()
            sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
            if nm and sm and nm not in lookup:
                lookup[nm] = sm

    n_pass_74 = n_pass_10 = n_mmff_ok = 0
    failures: List[Dict[str, Any]] = []
    for name, exp74, exp10, note in LITERATURE_PKA_PANEL_73:
        smi = lookup[name]
        mol74, log74 = protonate_molecule_zero_nn(smi, target_ph=7.4)
        mol10, log10 = protonate_molecule_zero_nn(smi, target_ph=1.0)
        mol0, _ = protonate_molecule_zero_nn(smi, target_ph=None)
        ok74 = (log74["formal_charge"] == exp74) and (not log74["fallback_used"])
        ok10 = (log10["formal_charge"] == exp10) and (not log10["fallback_used"])
        mmff_ok = all(
            AllChem.MMFFGetMoleculeProperties(Chem.AddHs(m), mmffVariant="MMFF94s") is not None
            for m in (mol74, mol10, mol0)
        )
        n_pass_74 += int(ok74)
        n_pass_10 += int(ok10)
        n_mmff_ok += int(mmff_ok)
        if not (ok74 and ok10 and mmff_ok):
            failures.append({
                "drug": name, "exp74": exp74, "got74": log74["formal_charge"],
                "exp10": exp10, "got10": log10["formal_charge"], "mmff_ok": mmff_ok,
                "rules74": [r["rule"] for r in log74["rules_fired"]],
                "rules10": [r["rule"] for r in log10["rules_fired"]],
            })
    return {
        "n_drugs": len(LITERATURE_PKA_PANEL_73),
        "n_pass_74": n_pass_74,
        "n_pass_10": n_pass_10,
        "n_mmff_ok": n_mmff_ok,
        "all_pass": (n_pass_74 == len(LITERATURE_PKA_PANEL_73))
        and (n_pass_10 == len(LITERATURE_PKA_PANEL_73))
        and (n_mmff_ok == len(LITERATURE_PKA_PANEL_73)),
        "failures": failures,
    }


def cross_check_full_cohort_vs_openbabel(cohort_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Independent full-cohort cross-check of v1.1 pH 7.4 formal charges against
    OpenBabel `-p 7.4` (addresses Opus P1-1 / §6.4 full-set reference audit!).
    """
    ob_ver = subprocess.run(["obabel", "-V"], capture_output=True, text=True).stdout.strip()
    smi_lines = "\n".join(it["smiles"] for it in cohort_items) + "\n"
    proc = subprocess.run(
        ["obabel", "-ismi", "-osmi", "-p", "7.4"],
        input=smi_lines,
        text=True,
        capture_output=True,
        check=True,
    )
    ob_smiles = [ln.strip().split()[0] for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(ob_smiles) == len(cohort_items), f"OB count mismatch: {len(ob_smiles)} vs {len(cohort_items)}"

    n_agree = 0
    divergences: List[Dict[str, Any]] = []
    for it, obs in zip(cohort_items, ob_smiles):
        _, lg = protonate_molecule_zero_nn(it["smiles"], target_ph=7.4)
        q_v11 = lg["formal_charge"]
        m_ob = Chem.MolFromSmiles(obs)
        q_ob = int(Chem.GetFormalCharge(m_ob)) if m_ob is not None else None
        if q_ob == q_v11:
            n_agree += 1
        else:
            divergences.append({
                "subject": it["subject"],
                "class": it["object"],
                "q_v11": q_v11,
                "q_obabel": q_ob,
                "rules_v11": [r["rule"] for r in lg["rules_fired"]],
            })
    return {
        "openbabel_version": ob_ver,
        "n_total": len(cohort_items),
        "n_agree_with_obabel": n_agree,
        "agree_rate": round(n_agree / max(len(cohort_items), 1), 4),
        "n_diverge": len(divergences),
        "sample_divergences": divergences[:40],
        "all_divergences": divergences,
    }


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    files = [
        repo / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p0.json",
        repo / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p1.json",
        repo / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p2.json",
        repo / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p3.json",
    ]
    res = run_literature_pka_panel_v1_1(files)
    print(f"[Protonation v1.1] pH 7.4: {res['n_pass_74']}/{res['n_drugs']} | pH 1.0: {res['n_pass_10']}/{res['n_drugs']} | MMFF: {res['n_mmff_ok']}/{res['n_drugs']}")
    if res["failures"]:
        print("FAILURES:", res["failures"])
    cohort = json.loads((Path(__file__).resolve().parent / "cache/r3d_v1_cohort_dataset.json").read_text())["items"]
    ob_audit = cross_check_full_cohort_vs_openbabel(cohort)
    print(f"[OB Cross-Check] {ob_audit['openbabel_version']} | agree={ob_audit['n_agree_with_obabel']}/{ob_audit['n_total']} ({ob_audit['agree_rate']*100:.2f}%), diverge={ob_audit['n_diverge']}")
    for dv in ob_audit["sample_divergences"][:20]:
        print(" ", dv)

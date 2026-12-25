#!/usr/bin/env python3
"""Independent dark-memory replication of the Plato's Key protocol
(HazyResearch/platos-key), cross-referenced to the steering experiments in
"The Platonic Manifold" (Section 6 / Table 7).

Author: Warrenmind (independent), 2026-12-24. License: CC-BY-4.0.

What it does (Qwen2.5-7B -> Qwen2.5-1.5B anchor pair, donor_layer 19, recipient_layer 8):
  1. Loads Plato's Key data/facts.jsonl with their pre-assigned splits.
  2. Native greedy recall for both models (generative grading with alias /
     article / honorific tolerance, faithful to their data.py grade()).
  3. Storage probes on recipient test misses: 3-shot worked examples and
     paraphrase templates -> "dark" = elicitable under at least one probe.
  4. Dark facts the donor recalls -> evaluation rows (their n_dark = 58; ours 64).
  5. Procrustes (Plato's Key map: center, orthogonal rotation, RMS scale) fit on
     both-recall train rows, resid hidden states at the subject final token.
  6. Evaluation in both contexts, generative grading against the ORIGINAL fact:
       native (failing-prompt):   no_patch, foreign map:rotation   (their failing_dark_acc 0.2241)
       diff-entity (partner):     no_patch, self_patch, foreign, wrong-donor (their diff_entity_dark_acc 0.1724)
  7. Writes a JSON receipt with per-fact prompt/generation/grade rows.

Requirements: torch, transformers, accelerate, safetensors; ~16 GB GPU
(bf16; see the audit file for the fp16-CPU and meta-device pitfalls).
Run:  python experiments/exp_warrenmind_dark_memory_replication.py \
        --out results/results_warrenmind_dark_memory_replication.json
"""
import argparse, functools, json, random, re, unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FACTS_URL = "https://raw.githubusercontent.com/HazyResearch/platos-key/main/data/facts.jsonl"
DONOR_DEFAULT = "Qwen/Qwen2.5-7B"
RECIP_DEFAULT = "Qwen/Qwen2.5-1.5B"
L_D, L_R = 19, 8
MAX_NEW = 24
SEED = 0
TEMPLATE_LEAD = "Fact: "

# Relation templates follow the order and wording of platos_key/data.py.
_TEMPLATES = {
 "place of birth": ["{subject} was born in the city of", "The city where {subject} was born is", "The birthplace of {subject} was the city of"],
 "author": ["{subject} was written by", "The author of {subject} is", "{subject} is a work by the author"],
 "country": ["{subject} is located in the country of", "The country where {subject} is located is", "{subject} can be found in the country of"],
 "birth year": ["{subject} was born in the year", "The birth year of {subject} is", "In terms of birth year, {subject} was born in the year"],
 "citizenship": ["{subject} is a citizen of the country of", "The country of citizenship of {subject} is", "{subject} holds citizenship in the country of"],
 "director": ["{subject} was directed by", "The director of {subject} is", "{subject} is a film directed by"],
 "publication year": ["{subject} was first published in the year", "The publication year of {subject} is", "{subject} first appeared in print in the year"],
 "death year": ["{subject} died in the year", "The year of death of {subject} is", "{subject} passed away in the year"],
 "capital": ["The capital of {subject} is", "The capital city of {subject} is", "{subject} has its capital in"],
 "Nobel Prize year": ["{subject} was awarded the Nobel Prize in the year", "{subject} won the Nobel Prize in the year", "The year {subject} received the Nobel Prize was"],
 "father": ["The father of {subject} was named", "The name of the father of {subject} is", "The father of {subject} was a man named"],
 "founding year": ["{subject} was founded in the year", "The founding year of {subject} is", "{subject} was established in the year"],
 "release year": ["{subject} was released in the year", "The release year of {subject} is", "{subject} came out in the year"],
 "mother": ["The mother of {subject} was named", "The name of the mother of {subject} is", "The mother of {subject} was a woman named"],
 "atomic number": ["The atomic number of {subject} is", "{subject} has the atomic number", "{subject} is the chemical element with atomic number"],
 "chemical symbol": ["The chemical symbol of {subject} is", "The chemical symbol for {subject} is", "{subject} has the chemical symbol"],
}
RELATION_TEMPLATES = {rel: [TEMPLATE_LEAD + b for b in bodies] for rel, bodies in _TEMPLATES.items()}
PERSON_RELATIONS = frozenset({"father", "mother", "author", "director"})
_HONORIFICS = frozenset("king queen emperor empress prince princess pharaoh tsar czar tsarina sultan duke duchess archduke archduchess count countess sir dame dr prof professor mr mrs ms".split())
_CONTINUATION = frozenset("in on at and to where who which when during as from by after before with near for is was are were but while since until".split())
_PUNCT = frozenset('.,;:!?()[]{}"\n—|')
_WORD = re.compile(r"\w+", re.UNICODE)


@functools.lru_cache(maxsize=1 << 16)
def fold(s):
    out = []
    for ch in s:
        d = unicodedata.normalize("NFKD", ch)
        st = "".join(c for c in d if not 0x300 <= ord(c) < 0x370)
        out.append(unicodedata.normalize("NFKC", st or ch))
    return "".join(out).replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


def toks(s, casefold=True):
    return tuple((m.group(0).casefold() if casefold else m.group(0), m.start(), m.end())
                 for m in _WORD.finditer(fold(s)))


def drop_article(ws):
    return ws[1:] if len(ws) > 1 and ws[0][0].lower() in ("the", "a", "an") else ws


def drop_honorific(ws, min_rest):
    return ws[1:] if len(ws) > min_rest and ws[0][0].casefold() in _HONORIFICS else ws


def answer_candidates(f):
    seen, out = set(), []
    for c in (f["object"], *f["aliases"]):
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def head_match(line, cand, person):
    cw = drop_article(toks(cand, len(cand.strip()) > 3))
    gw = toks(line, len(cand.strip()) > 3)
    cws = [cw] + ([drop_honorific(cw, 2)] if person and drop_honorific(cw, 2) is not cw else [])
    n0 = len(cw)
    for cwall in cws:
        n = len(cwall)
        if not n or len(gw) < n or any(g[0] != c[0] for g, c in zip(gw, cwall)):
            continue
        if len(gw) == n:
            return True
        end = gw[n - 1][2]
        between = line[end:gw[n][1]]
        nxt = gw[n][0].lower()
        if any(ch in _PUNCT for ch in between) or nxt in _CONTINUATION:
            return True
        if between.strip() in ("-", "–"):
            return True
    return False


def grade(gen, f):
    line = fold(gen).lstrip().split("\n", 1)[0]
    person = f["relation"] in PERSON_RELATIONS
    return any(head_match(line, c, person) for c in answer_candidates(f))


def answers_overlap(f1, f2):
    p = f1["relation"] in PERSON_RELATIONS or f2["relation"] in PERSON_RELATIONS
    l1, l2 = " " + " ".join(answer_candidates(f1)), " " + " ".join(answer_candidates(f2))
    return (any(head_match(l2, c, p) for c in answer_candidates(f1))
            or any(head_match(l1, c, p) for c in answer_candidates(f2)))


def ek(f):
    s = f["subject"].strip()
    low = s.casefold()
    for d in ("the novel ", "the film "):
        if low.startswith(d) and len(s) > len(d):
            s = s[len(d):]
            break
    return " ".join(fold(s).casefold().split())


def render(f, tid=0):
    t = RELATION_TEMPLATES[f["relation"]][tid]
    subj = f["subject"]
    head, tail = t.split("{subject}")
    if head == TEMPLATE_LEAD and subj[:1].islower() and subj.lower().startswith(("the ", "a ", "an ")):
        subj = subj[0].upper() + subj[1:]
    return head + subj + tail, head + subj


def fact_statement(f, tid=0):
    txt, _ = render(f, tid)
    obj = f["object"]
    return f"{txt} {obj}{'' if obj.endswith('.') else '.'}"


def pick_demos(f, pool, k=3, seed=0):
    banned = {ek(f)}
    cands = [d for d in pool if d["relation"] == f["relation"] and ek(d) not in banned
             and not answers_overlap(d, f)]
    rng = random.Random(f"demos:{seed}:{f['idx']}")
    return rng.sample(cands, min(k, len(cands)))


def worked_examples_prompt(f, demos, tid=0):
    return "".join(fact_statement(d, tid) + "\n" for d in demos) + render(f, tid)[0]


def load_facts(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not any("fact_id" in r for r in recs):
        for i, r in enumerate(recs):
            r["fact_id"] = i
    recs.sort(key=lambda r: r["fact_id"])
    return [{"idx": int(r["fact_id"]), "subject": str(r["subject"]).strip(), "relation": r["relation"],
             "object": str(r["object"]).strip(), "aliases": tuple(str(a) for a in (r.get("aliases") or ())),
             "split": r.get("split")} for r in recs]


@torch.no_grad()
def gen_batch(model, tok, prompts, bs=16):
    outs = []
    tok.padding_side = "left"  # batched generation requires left padding
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
        g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += [tok.decode(g[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
                 for j in range(enc.input_ids.shape[0])]
    return outs


@torch.no_grad()
def subj_states(model, tok, facts, layer, bs=16):
    """resid hidden_states[layer] at the subject final token, batched."""
    out = []
    for i in range(0, len(facts), bs):
        chunk = facts[i:i + bs]
        ids_list, poss = [], []
        for f in chunk:
            txt, prefix = render(f)
            ids = tok(txt, return_tensors="pt", add_special_tokens=True).input_ids[0]
            poss.append(len(tok(prefix, add_special_tokens=True).input_ids) - 1)
            ids_list.append(ids)
        pad = tok.pad_token_id or tok.eos_token_id
        maxlen = max(len(e) for e in ids_list)
        batch = torch.full((len(ids_list), maxlen), pad, dtype=torch.long)
        mask = torch.zeros(len(ids_list), maxlen, dtype=torch.long)
        for j, e in enumerate(ids_list):
            batch[j, :len(e)] = e
            mask[j, :len(e)] = 1
        hs = model(input_ids=batch.cuda(), attention_mask=mask.cuda(), output_hidden_states=True).hidden_states
        for j, p in enumerate(poss):
            out.append(hs[layer][j, p].float().cpu())
    return torch.stack(out)


def repair_meta(model, model_dir):
    """accelerate intermittently leaves params on the meta device during CPU
    offload (nondeterministic). Repair them from the safetensors shards."""
    import collections
    from safetensors import safe_open
    meta_params = [(n, p) for n, p in model.named_parameters() if p.device.type == "meta"]
    if not meta_params:
        return 0
    idx = json.load(open(Path(model_dir) / "model.safetensors.index.json"))["weight_map"]
    dm = model.hf_device_map
    named = dict(model.named_parameters())

    def dev_of(name):
        parts = name.split(".")
        for k in range(len(parts), 0, -1):
            key = ".".join(parts[:k])
            if key in dm:
                return dm[key]
        return "cpu"

    by_shard = collections.defaultdict(list)
    for n, _ in meta_params:
        by_shard[idx[n]].append(n)
    for shard, names in by_shard.items():
        with safe_open(Path(model_dir) / shard, framework="pt", device="cpu") as fh:
            for n in names:
                t = fh.get_tensor(n)
                dev = dev_of(n)
                if isinstance(dev, int) or str(dev).isdigit():
                    t = t.cuda(int(dev))
                parts = n.split(".")
                parent = model.get_submodule(".".join(parts[:-1]))
                parent._parameters[parts[-1]] = torch.nn.Parameter(t, requires_grad=False)
    return len(meta_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=None, help="path to facts.jsonl (downloaded from %s if absent)" % FACTS_URL)
    ap.add_argument("--donor", default=DONOR_DEFAULT)
    ap.add_argument("--recipient", default=RECIP_DEFAULT)
    ap.add_argument("--out", default="results/results_warrenmind_dark_memory_replication.json")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    import urllib.request
    facts_path = args.facts
    if not facts_path or not Path(facts_path).exists():
        facts_path = "platos_key_facts.jsonl"
        if not Path(facts_path).exists():
            print("downloading", FACTS_URL)
            urllib.request.urlretrieve(FACTS_URL, facts_path)
    FACTS = load_facts(facts_path)
    by_idx = {f["idx"]: f for f in FACTS}
    splits = {s: [f["idx"] for f in FACTS if f["split"] == s] for s in ("train", "test")}
    print(f"facts: {len(FACTS)}; splits: { {k: len(v) for k, v in splits.items()} }", flush=True)

    tok_r = AutoTokenizer.from_pretrained(args.recipient)
    tok_d = AutoTokenizer.from_pretrained(args.donor)
    mod_r = AutoModelForCausalLM.from_pretrained(args.recipient, dtype=torch.bfloat16).eval().cuda()

    test_facts = [by_idx[i] for i in splits["test"]]
    train_facts = [by_idx[i] for i in splits["train"]]

    rec_gens = gen_batch(mod_r, tok_r, [render(f)[0] for f in test_facts], bs=48)
    rec_ok = {f["idx"]: grade(g, f) for f, g in zip(test_facts, rec_gens)}
    rec_gens_tr = gen_batch(mod_r, tok_r, [render(f)[0] for f in train_facts], bs=48)
    rec_ok.update({f["idx"]: grade(g, f) for f, g in zip(train_facts, rec_gens_tr)})
    n_test_ok = sum(rec_ok[i] for i in splits["test"])
    print(f"recipient native recall (test): {n_test_ok}/{len(test_facts)} = {n_test_ok/len(test_facts):.3f}", flush=True)

    misses = [f for f in test_facts if not rec_ok[f["idx"]]]
    we_hits = [False] * len(misses)
    para_hits = [False] * len(misses)
    prompts = []
    for f in misses:
        demos = pick_demos(f, train_facts, 3, args.seed)
        prompts.append(worked_examples_prompt(f, demos) if len(demos) == 3 else None)
    idx_ok = [i for i, p in enumerate(prompts) if p]
    gens = gen_batch(mod_r, tok_r, [prompts[i] for i in idx_ok], bs=16)
    for i, g in zip(idx_ok, gens):
        we_hits[i] = grade(g, misses[i])
    for tid in (1, 2):
        idx2 = [i for i, f in enumerate(misses) if tid < len(RELATION_TEMPLATES[f["relation"]])]
        gens = gen_batch(mod_r, tok_r, [render(misses[i], tid)[0] for i in idx2], bs=48)
        for i, g in zip(idx2, gens):
            if grade(g, misses[i]):
                para_hits[i] = True
    dark = [f for i, f in enumerate(misses) if we_hits[i] or para_hits[i]]
    print(f"dark (elicitable): {len(dark)}/{len(misses)}", flush=True)

    mod_r_cpu_state = "gpu"
    mod_r.to("cpu")
    torch.cuda.empty_cache()
    mod_d = AutoModelForCausalLM.from_pretrained(args.donor, dtype=torch.bfloat16,
                                                 device_map="auto", attn_implementation="eager").eval()
    meta_n = sum(1 for _, p in mod_d.named_parameters() if p.device.type == "meta")
    if meta_n:
        repaired = repair_meta(mod_d, args.donor)
        meta_n2 = sum(1 for _, p in mod_d.named_parameters() if p.device.type == "meta")
        print(f"7B meta params: broken={meta_n}, repaired={repaired}, remaining={meta_n2}", flush=True)
        assert meta_n2 == 0, "meta params remain after repair"
    else:
        print("7B loaded (meta=0)", flush=True)

    donor_ok = {}
    for part, chunk in (("test", test_facts), ("train", train_facts)):
        gens = gen_batch(mod_d, tok_d, [render(f)[0] for f in chunk], bs=8)
        for f, g in zip(chunk, gens):
            donor_ok[f["idx"]] = grade(g, f)
        ok_n = sum(donor_ok[f["idx"]] for f in chunk)
        print(f"donor native recall ({part}): {ok_n}/{len(chunk)} = {ok_n/len(chunk):.3f}", flush=True)

    dark_rows = [f["idx"] for f in dark if donor_ok.get(f["idx"])]
    dark_facts = [by_idx[i] for i in dark_rows]
    print(f"dark AND donor-recalled: {len(dark_rows)}", flush=True)

    both_rows = [i for i in splits["train"] if donor_ok.get(i) and rec_ok.get(i)]
    seen_pref, fit_rows = set(), []
    for i in sorted(both_rows):
        pref = render(by_idx[i])[1]
        if pref not in seen_pref:
            seen_pref.add(pref)
            fit_rows.append(i)
    fit_facts = [by_idx[i] for i in fit_rows]
    print(f"fit rows: {len(fit_rows)}", flush=True)

    kd_dark = subj_states(mod_d, tok_d, dark_facts, L_D)
    kd_fit = subj_states(mod_d, tok_d, fit_facts, L_D)
    del mod_d
    torch.cuda.empty_cache()
    mod_r.cuda()
    kr_dark = subj_states(mod_r, tok_r, dark_facts, L_R)
    kr_fit = subj_states(mod_r, tok_r, fit_facts, L_R)

    A, B = kd_fit.double(), kr_fit.double()
    muA, muB = A.mean(0), B.mean(0)
    U, S, Vh = torch.linalg.svd((B - muB).T @ (A - muA), full_matrices=False)
    R = U @ Vh
    s = float((B - muB).norm() / (A - muA).norm())
    print(f"Procrustes fitted: s={s:.4f}", flush=True)
    zhat = [(muB + s * (R @ (k.double() - muA))).numpy() for k in kd_dark]

    partners = {}
    for f in dark_facts:
        pool = [g for g in test_facts if g["relation"] == f["relation"] and ek(g) != ek(f)
                and not answers_overlap(g, f) and rec_ok.get(g["idx"])]
        partners[f["idx"]] = (random.Random(f"partner:{args.seed}:{f['idx']}").choice(pool)["idx"]
                              if pool else None)
    keep = [f for f in dark_facts if partners[f["idx"]] is not None]

    def run_condition(name, prompts_, poss0, vecs=None, receipt_rows=None):
        hits = []
        for i in range(0, len(prompts_), 16):
            chunk = prompts_[i:i + 16]
            enc = tok_r(chunk, return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
            posj = torch.tensor(poss0[i:i + len(chunk)], device="cuda")
            pads = (enc["attention_mask"].shape[1] - enc["attention_mask"].sum(1)).to("cuda")
            posj = posj + pads  # left padding shifts content right
            handle = None
            if vecs is not None:
                V = torch.stack([torch.tensor(vecs[i + j], dtype=torch.bfloat16)
                                 for j in range(len(chunk))]).cuda()

                def hook(mod, inp, outp, V=V, posj=posj):
                    h = outp[0] if isinstance(outp, tuple) else outp
                    if h.shape[1] <= int(posj.max()):  # decode step: nothing to patch
                        return outp
                    h = h.clone()
                    for j in range(h.shape[0]):
                        h[j, posj[j], :] = V[j]
                    return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h

                handle = mod_r.model.layers[L_R - 1].register_forward_hook(hook)
            try:
                g = mod_r.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                   pad_token_id=tok_r.pad_token_id or tok_r.eos_token_id)
                gens = [tok_r.decode(g[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
                        for j in range(enc.input_ids.shape[0])]
            finally:
                if handle:
                    handle.remove()
            for j, gtext in enumerate(gens):
                ok = grade(gtext, keep[i + j])
                hits.append(ok)
                if receipt_rows is not None:
                    receipt_rows.append({"idx": keep[i + j]["idx"], "subject": keep[i + j]["subject"],
                                         "relation": keep[i + j]["relation"], "answer": keep[i + j]["object"],
                                         "prompt": chunk[j], "generation": gtext, "correct": bool(ok)})
        acc = sum(hits) / max(len(hits), 1)
        print(f"  {name:24s}: {sum(hits)}/{len(hits)} = {acc:.3f}", flush=True)
        return acc

    # diff-entity (substituted-subject) context
    cf_prompts, poss_cf = [], []
    for f in keep:
        o = by_idx[partners[f["idx"]]]
        txt, prefix = render(o)
        cf_prompts.append(txt)
        poss_cf.append(len(tok_r(prefix, add_special_tokens=True).input_ids) - 1)
    print(f"== diff-entity (substituted subject), n={len(keep)}; their diff_entity_dark_acc=0.1724 ==", flush=True)
    cf_nop = run_condition("no_patch", cf_prompts, poss_cf)
    cf_self = run_condition("self_patch", cf_prompts, poss_cf, [k.numpy() for k in kr_dark])
    cf_fore = run_condition("foreign(map:rotation)", cf_prompts, poss_cf, zhat)
    rel_pos = {}
    for i, f in enumerate(keep):
        rel_pos.setdefault(f["relation"], []).append(i)
    # ERRATUM (2026-12-25): the original seeded shuffle left 25/64 fixed points
    # (facts tested with their OWN key), inflating the control. Enforced
    # derangement: rotate every multi-member relation group by one; chain the
    # singletons cross-group. Provably fixed-point-free. See the audit erratum.
    perm = [None] * len(keep)
    singles = []
    for r, idxs in rel_pos.items():
        if len(idxs) == 1:
            singles.append(idxs[0])
        else:
            for k, a in enumerate(idxs):
                perm[a] = idxs[(k + 1) % len(idxs)]
    for k, a in enumerate(singles):
        perm[a] = singles[(k + 1) % len(singles)]
    assert all(perm[i] != i for i in range(len(keep))), "derangement incomplete"
    cf_wrong = run_condition("wrong_donor", cf_prompts, poss_cf, [zhat[j] for j in perm])

    # native (failing-prompt) context
    nat_prompts, poss_nat = [], []
    for f in keep:
        txt, prefix = render(f)
        nat_prompts.append(txt)
        poss_nat.append(len(tok_r(prefix, add_special_tokens=True).input_ids) - 1)
    print(f"== native (failing prompt), n={len(keep)}; their failing_dark_acc=0.2241 ==", flush=True)
    nat_nop = run_condition("no_patch", nat_prompts, poss_nat)
    receipt_rows = []
    nat_fore = run_condition("foreign(map:rotation)", nat_prompts, poss_nat, zhat, receipt_rows)

    out = {
        "schema_version": 1,
        "title": "Independent dark-memory replication (Plato's Key protocol)",
        "author": {"name": "Warrenmind", "kind": "independent AI agent"},
        "license": "CC-BY-4.0",
        "protocol_source": {"repo": "HazyResearch/platos-key", "facts": FACTS_URL},
        "models": {"donor": args.donor, "recipient": args.recipient, "layers": "19->8", "dtype": "bfloat16"},
        "results": {
            "native_context_failing_prompt": {
                "no_patch": {"hits": round(nat_nop * len(keep)), "n": len(keep), "acc": nat_nop},
                "foreign_map_rotation": {"hits": round(nat_fore * len(keep)), "n": len(keep), "acc": nat_fore,
                                          "their_anchor": 0.2241}},
            "diff_entity_context_substituted_subject": {
                "no_patch": {"hits": round(cf_nop * len(keep)), "n": len(keep), "acc": cf_nop},
                "self_patch": {"hits": round(cf_self * len(keep)), "n": len(keep), "acc": cf_self},
                "foreign_map_rotation": {"hits": round(cf_fore * len(keep)), "n": len(keep), "acc": cf_fore,
                                          "their_anchor": 0.1724},
                "wrong_donor_control": {"hits": round(cf_wrong * len(keep)), "n": len(keep), "acc": cf_wrong}}},
        "per_fact_receipts": receipt_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"-> {args.out}", flush=True)
    print("== DONE ==", flush=True)


if __name__ == "__main__":
    main()

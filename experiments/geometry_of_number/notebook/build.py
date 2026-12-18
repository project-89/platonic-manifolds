"""Make the offline edition from the working Markdown, illustrations and proof archive."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
ROOT = TRACK.parents[1]
DOC = ROOT / "docs/geometry_of_number"
DATA = ROOT / "results/geometry_of_number"
BOOK = DATA / "notebook.html"
SEAL = DATA / "notebook.sha256"
CHAPTERS = {DOC / name: slug for name, slug in [
    ("README.md", "notebook"), ("RESPONSE.md", "response"),
    ("PROGRAM.md", "research"), ("LEAN.md", "proofs")]}
FIGURES = {
    DATA / "faithful_crystal/comparison.html": ("faithful-crystal", "When crystals refuse to collapse into shadows", 880, 1680),
    DATA / "arith_clash/comparison.html": ("arith-clash", "When addition and multiplication clash on a living gauge lattice", 960, 1420),
    DATA / "river_flood/comparison.html": ("river", "Can a living map survive a flood?", 900, 1080),
    DATA / "hidden_source/comparison.html": ("hidden", "Can the reader learn which absences matter?", 655, 850),
    DATA / "exception/comparison.html": ("exception", "When is an absence a clue?", 560, 750),
    DATA / "unknown_rules/comparison.html": ("rules", "What if the rule is hidden?", 600, 740),
    DATA / "discover/comparison.html": ("discover", "Can we discover the explanations?", 595, 900),
    DATA / "ask_once/comparison.html": ("ask", "Which question settles a different prediction?", 585, 720),
    DATA / "compatibility/comparison.html": ("allowed", "Anonymous groups · When should we refuse an answer?", 500, 665),
    DATA / "role_blind/comparison.html": ("blind", "Anonymous groups · Is there a missing member?", 470, 600),
    DATA / "offset_probe/comparison.html": ("offset", "History · Can opposite memories sound alike?", 570, 755),
    DATA / "primes/depth/paths.html": ("depth", "Arithmetic · How many tables remain possible?", 465, 590),
    HERE / "followup.html": ("adapt", "Arithmetic · When the first reply changes the question", 590, 960),
    DATA / "strength_time/comparison.html": ("strength", "History · Changing the starting strength", 690, 880),
    DATA / "strength_time/quiet.html": ("quiet", "History · Matched silent endpoints", 500, 700),
    HERE / "question.html": ("square", "Arithmetic · One question, different goals", 590, 820),
    DATA / "second_probe/comparison.html": ("probe", "History · What a second question adds", 575, 820),
    HERE / "packed.html": ("carry", "Arithmetic · Which question would settle it?", 475, 660),
    DATA / "turn_code/comparison.html": ("delays", "History · Reading two turns without the time", 590, 800),
    DATA / "directional/comparison.html": ("turns", "History · Can two turns survive together?", 610, 815),
    DATA / "response/comparison.html": ("mirrors", "History · Inverse choices, memory and direction", 734, 1020),
    DATA / "universes/comparison.html": ("universes", "Product tables · Simultaneous and delayed touches", 576, 716),
    DATA / "trace/comparison.html": ("trace", "Experiment · When can a quiet listener remember?", 635, 785),
    DATA / "living/comparison.html": ("living", "Measurement · Read a missing product", 590, 724),
    HERE / "response.html": ("impulse", "Response · What survives a nudge?", 565, 736),
    HERE / "settling.html": ("settle", "Settlement · Nudge a product and follow the factors", 455, 795),
    HERE / "plane.html": ("plane", "Bivector · Turn an arrow", 284, 498),
    HERE / "choice.html": ("choice", "Counterfactual · Hide the correct product", 508, 620),
    TRACK / "clifford_cycle/clock.html": ("hands", "Rephasing · Move a clock hand", 455, 736),
    DATA / "order_clues/comparison.html": ("order", "Comparisons · Add order clues", 620, 758),
    DATA / "comparison.html": ("language", "Laboratory · Word order, anonymous products and shared factors", 695, 1130),
}
PROOF_DIRS = ("lean", "order_clues/lean", "order_clues/sampling",
              "order_clues/sampling/general", "clifford_cycle", "operations", "choice", "response")
MD = MarkdownIt("commonmark", {"html": False}).enable("table")


def slug(text):
    return re.sub("[^a-z0-9]+", "-", text.lower()).strip("-")


def path_key(file):
    return str(file.relative_to(ROOT))


def key(file):
    return "ref-" + slug(path_key(file))


def checked_proofs():
    """Collect sources covered by final receipts, counting shared imports only once."""
    declarations = set()
    records = []
    for folder in PROOF_DIRS:
        receipt = TRACK / folder / "receipt.json"
        proofs = json.loads(receipt.read_bytes())["proofs"]
        for name, item in proofs.items():
            src = receipt.parent / name
            if sha256(src.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path_key(src))
            records.append(src)
            if declarations.intersection(item["dependencies"]):
                raise ValueError("Duplicate local declaration")
            declarations.update(item["dependencies"])
        records.append(receipt)
    # Later receipts use one file each and the pinned Foundation environment.
    for prefix in ("trace/lean", "universes/lean", "universes/interaction",
                   "inversion/lean", "orientation_proof", "directional_proof", "primitive_rays",
                   "additive_view", "finite_response", "prime_endpoint", "turn_code_proof", "packed_proof",
                   "second_probe_proof", "square_proof", "strength_time_proof", "quiet_flow_proof",
                   "adaptive_square_proof", "offset_bound", "minimum_proof",
                   "ring_rotation", "role_blind_proof", "overcompletion", "cut_certificate",
                   "question_proof", "question_closure_proof", "discover_proof",
                   "discover_acceleration", "unknown_rules_proof", "blind_rules_proof",
                   "sign_chain_proof", "small_sample_proof",
                   "exception_proof", "exception_likelihood", "exception_gap", "hidden_exposure", "hidden_mixture",
                   "river_flood_proof", "arith_clash_proof", "faithful_crystal_proof"):
        folder = TRACK / prefix
        receipt = folder / "receipt.json"
        item = json.loads(receipt.read_bytes())
        src = folder / item["proof"]
        if (sha256(src.read_bytes()).hexdigest() != item["sha256"]
                or declarations.intersection(item["dependencies"])):
            raise ValueError(path_key(src))
        for name, digest in item.get("local_sha256", {}).items():
            if sha256((TRACK / name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
        declarations.update(item["dependencies"])
        records.extend((src, receipt))
    return records, len(declarations)


def chapter(source, references):
    prefix = CHAPTERS[source]
    tokens = MD.parse(source.read_text())
    headings = []
    for idx, block in enumerate(tokens):
        if block.type == "heading_open" and block.tag == "h3":
            name = tokens[idx+1].content
            anchor = prefix + "-" + slug(name)
            block.attrSet("id", anchor)
            headings.append(f'<a href="#{anchor}">{escape(name)}</a>')
        for item in block.children or []:
            if item.type != "link_open":
                continue
            href = item.attrGet("href")
            if href.startswith("https://github.com/openai/math/blob/"):
                item.attrSet("target", "_blank")
                item.attrSet("rel", "noopener noreferrer")
                continue
            target = (source.parent / href).resolve()
            target.relative_to(ROOT)
            if target in CHAPTERS:
                anchor = CHAPTERS[target]
            elif target in FIGURES:
                anchor = FIGURES[target][0]
            elif target == BOOK:
                anchor = "contents"
            else:
                if not target.is_file():
                    raise ValueError(f"Missing notebook source {path_key(target)}")
                references.add(target)
                anchor = key(target)
            item.attrSet("href", "#" + anchor)
    body = MD.renderer.render(tokens, MD.options, {})
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    body = body.replace('<h2>Technical Details &amp; Receipts</h2>',
                        '<h2>Technical Details &amp; Receipts</h2><nav class="sections">' +
                        "".join(headings) + "</nav>")
    illustrations = {
        "notebook": [("The shipping limit", "order"),
                     ("The imaginary unit in a real plane", "plane"),
                     ("Giving each number a clock", "hands"),
                     ("Giving each number a clock", "settle"),
                     ("When does a difference count?", "choice")],
        "response": [("Touch just one clock", "impulse"),
                     ("Reading a hidden product", "living"),
                     ("A memory with a deadline", "trace"),
                     ("When grouping changes the answer", "universes"),
                     ("When a mirror leaves a trace", "mirrors"),
                     ("Can two turns survive together?", "turns"),
                     ("Reading two turns without the time", "delays"),
                     ("When a square is missing", "carry"),
                     ("What the returning force tells us", "probe"),
                     ("Which square would you ask for?", "square"),
                     ("When a clock starts stronger", "strength"),
                     ("What stays fixed during silence?", "quiet"),
                     ("When the first reply changes the question", "adapt"),
                     ("Can a listener recover the hidden offset?", "offset"),
                     ("What would guarantee every table?", "depth"),
                     ("When no one tells us which symbol is the product", "blind"),
                     ("When is a proposed partner legal?", "allowed"),
                     ("Which question settles a different prediction?", "ask"),
                     ("Can we discover the explanations?", "discover"),
                     ("What if the rule is hidden?", "rules"),
                     ("When is an absence a clue?", "exception"),
                     ("Can the reader learn which absences matter?", "hidden"),
                     ("Can a living map survive a flood?", "river"),
                     ("When addition and multiplication clash", "arith-clash"),
                     ("When crystals refuse to collapse into shadows", "faithful-crystal")],
    }
    for title, fig in illustrations.get(prefix, []):
        pattern = re.compile('(<h3 id="' + prefix + '-' + slug(title) + '".*?)(?=<h3 |$)', re.S)
        body, n = pattern.subn(lambda m: m[1] + figure(fig), body)
        if n != 1:
            raise ValueError(title)
    if prefix == "notebook":
        body += figure("language")
    return f'<article id="{prefix}">{body}<a class="up" href="#contents">Back to contents ↑</a></article>'


def figure(label):
    path, (_slug, title, h, narrow) = next(row for row in FIGURES.items() if row[1][0] == label)
    content = path.read_text()
    return (f'<details id="{label}" class="demo"><summary>{escape(title)}</summary>'
            f'<iframe sandbox="allow-scripts" loading="lazy" title="{escape(title)}" '
            f'style="--height:{h}px;--narrow:{narrow}px" srcdoc="{escape(content)}"></iframe></details>')


def build():
    proof_files, count = checked_proofs()
    sources = set(proof_files)
    for folder in ("offset_probe", "primes/depth", "role_blind", "compatibility", "compatibility_tie",
                   "ask_once", "ask_closure", "discover", "unknown_rules", "exception", "hidden_source",
                   "river_flood", "arith_clash", "faithful_crystal"):
        sources.add(DATA / folder / "SHA256SUMS")
        for name in ("PROTOCOL.md", "REVIEW.md", "POST_RUN_REVIEW.md", "REPLAY.md"):
            sources.add(TRACK / folder / name)
    sources.update((TRACK / "hidden_source/WEAK_REVIEW.md", TRACK / "hidden_source_audit/check.py"))
    sources.update((DATA / "strength_time/SHA256SUMS", TRACK / "strength_time/PROTOCOL.md",
                    TRACK / "strength_time/REVIEW.md", TRACK / "strength_time/POST_RUN_REVIEW.md",
                    TRACK / "strength_time/QUIET_REVIEW.md",
                    DATA / "second_probe/SHA256SUMS", TRACK / "second_probe/PROTOCOL.md",
                    TRACK / "second_probe/REVIEW.md", TRACK / "second_probe/POST_RUN_REVIEW.md",
                    DATA / "turn_code/SHA256SUMS", TRACK / "turn_code/PROTOCOL.md",
                    TRACK / "turn_code/REVIEW.md", TRACK / "turn_code/POST_RUN_REVIEW.md",
                    DATA / "directional/SHA256SUMS", TRACK / "directional/PROTOCOL.md",
                    TRACK / "directional/REVIEW.md", TRACK / "directional/POST_RUN_REVIEW.md",
                    TRACK / "directional_proof/REVIEW.md", DATA / "response/SHA256SUMS", TRACK / "inversion/REVIEW.md",
                    TRACK / "inversion/POST_RUN_REVIEW.md", TRACK / "inversion/PROTOCOL.md",
                    TRACK / "capacity/PROTOCOL.md", TRACK / "dimensions/PROTOCOL.md",
                    DATA / "universes/SHA256SUMS", TRACK / "universes/REVIEW.md",
                    TRACK / "universes/TABLES.md", TRACK / "universes/POST_RUN_REVIEW.md",
                    DATA / "trace/SHA256SUMS", TRACK / "trace/REVIEW.md",
                    DATA / "living/SHA256SUMS", TRACK / "living/REVIEW.md", TRACK / "living/FREE.md",
                    DATA / "receipts.sha256", DATA / "order_clues/receipts.sha256",
                    TRACK / "order_clues/PROTOCOL.md", TRACK / "order_clues/REVIEW.md"))
    story = "".join(chapter(path, sources) for path in CHAPTERS)
    records = []
    for path in sorted(sources):
        records.append(f'<details class="record" id="{key(path)}"><summary>{escape(path_key(path))}</summary>'
                       f'<pre>{escape(path.read_text())}</pre></details>')
    html = (HERE / "edition.html").read_text()
    for token, value in (("{{COUNT}}", str(count)), ("{{STORY}}", story), ("{{FILES}}", "".join(records))):
        html = html.replace(token, value)
    ids = re.findall(r' id="([^"]+)"', html)
    links = set(re.findall(r' href="#([^"]+)"', html))
    if len(ids) != len(set(ids)) or links.difference(ids):
        raise ValueError(f"Nonunique or missing anchor {links.difference(ids)}")
    return html.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh only this edition and sidecar")
    data = build()
    digest = sha256(data).hexdigest() + "  notebook.html\n"
    if parser.parse_args().write:
        BOOK.write_bytes(data)
        SEAL.write_text(digest)
    if BOOK.read_bytes() != data or SEAL.read_text() != digest:
        raise SystemExit("Edition or sidecar differs. Inspect inputs and rebuild intentionally.")
    print(digest.strip())

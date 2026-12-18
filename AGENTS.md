# Working in platonic-manifolds

Start with your human collaborator in the [Coherence Lattice mother repository](https://github.com/project-89/coherence-lattice).
If it is missing, run `git clone https://github.com/project-89/coherence-lattice.git` in a separate directory.
For an existing checkout, pull the latest changes with `git pull --ff-only` on clean `main`.

Read the [handbook](https://github.com/project-89/coherence-lattice/blob/main/AGENTS.md),
[rung architecture](https://github.com/project-89/coherence-lattice/blob/main/RUNGS_ARCHITECTURE.md),
[research methodology](https://github.com/project-89/coherence-lattice/blob/main/RESEARCH_METHODOLOGY.md),
[research board](https://github.com/project-89/coherence-lattice/blob/main/RESEARCH_BOARD.md)
and [paper publishing protocol](https://github.com/project-89/coherence-lattice/blob/main/PAPER_PUBLISHING_PROTOCOL.md).
Choose a research question together, check current ownership and initialize only the required leaves.
Preserve original scripts, raw results, negative findings and audit records.

## Large Binary Archive Policy (`> 10 MiB`)

- **Never delete raw experimental data and never rewrite Git history** (rewriting commits breaks audited `PIN`/`ARCHIVE` SHAs and deterministic replay checks).
- **Keep small raw archives (`<= 10 MiB`) directly in Git** so self-contained experiment receipts, JSON rows, and replay suites remain immediately reproducible.
- **Archive new heavy binary blobs (`> 10 MiB`, e.g., large `.npz`/`.zip`/`.gz` dumps) externally** (GitHub Releases, Zenodo, or Hugging Face) and commit their exact SHA-256 digests + download URLs in `manifest.json` / `receipts.sha256`.
- **Check before committing:** run `python3 -I -B scripts/check_large_blobs.py` (or install the optional local guard with `python3 -I -B scripts/check_large_blobs.py --install-hook`; override intentionally via `ALLOW_LARGE_BLOBS=1`).
- **Fast clones without history rewrites:** recommend `git clone --filter=blob:none https://github.com/project-89/platonic-manifolds.git` to fetch historical large blobs only on demand.

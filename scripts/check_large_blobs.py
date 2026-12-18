#!/usr/bin/env python3
"""Guard against accidentally committing > 10 MiB binary blobs to Git.

Never deletes existing data or rewrites Git history. Instead, checks newly
staged blobs, a commit range, or working-tree paths before committing so heavy
binary archives (> 10 MiB .npz/.zip/.gz/etc.) are published externally with
exact SHA-256 digests and URLs recorded in manifest.json / receipts.sha256.

Usage:
    python3 -I -B scripts/check_large_blobs.py                 # checks --staged
    python3 -I -B scripts/check_large_blobs.py --staged --max-mib 10
    python3 -I -B scripts/check_large_blobs.py --range BASE HEAD
    python3 -I -B scripts/check_large_blobs.py --paths results/
    python3 -I -B scripts/check_large_blobs.py --install-hook
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_MIB = 10.0
BYTES_PER_MIB = 1024 * 1024
HOOK_MARKER = "# check_large_blobs.py (managed)"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE)


def format_mib(num_bytes: int) -> str:
    return f"{num_bytes / BYTES_PER_MIB:.2f} MiB"


def blob_sizes(oids: list[bytes]) -> dict[bytes, int]:
    """Batch-query Git blob sizes in a single cat-file subprocess."""
    if not oids:
        return {}
    unique = list(dict.fromkeys(oids))
    payload = b"\n".join(unique) + b"\n"
    out = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objectsize)"],
        input=payload,
        stderr=subprocess.PIPE,
    )
    lines = out.splitlines()
    if len(lines) != len(unique):
        raise RuntimeError(f"Unexpected cat-file output length: {len(lines)} != {len(unique)}")
    return {oid: int(size_str.strip()) for oid, size_str in zip(unique, lines)}


def collect_diff_entries(label: str, *diff_args: str) -> list[tuple[str, str, bytes]]:
    """Collect newly added/modified blob entries from a git diff/diff-tree call."""
    raw = git(
        *diff_args,
        "--raw",
        "-z",
        "--no-abbrev",
        "--no-renames",
        "--diff-filter=AMT",
        "--ignore-submodules=none",
    )
    if not raw:
        return []
    parts = raw.split(b"\0")
    entries: list[tuple[str, str, bytes]] = []
    for i in range(0, len(parts) - 1, 2):
        meta = parts[i].strip()
        if not meta:
            continue
        fields = meta.split()
        if len(fields) < 5:
            continue
        _, mode, old_oid, new_oid, _ = fields[:5]
        path = os.fsdecode(parts[i + 1])
        if mode == b"160000" or old_oid == new_oid or not new_oid.strip(b"0"):
            continue
        entries.append((label, path, new_oid))
    return entries


def filter_oversized(
    entries: list[tuple[str, str, bytes]], threshold_bytes: int
) -> list[tuple[str, str, int]]:
    sizes = blob_sizes([oid for _, _, oid in entries])
    return [
        (label, path, sizes[oid])
        for label, path, oid in entries
        if sizes[oid] > threshold_bytes
    ]


def scan_diff_raw(label: str, threshold_bytes: int, *diff_args: str) -> list[tuple[str, str, int]]:
    """Inspect newly added/modified blobs directly from the Git object store."""
    return filter_oversized(collect_diff_entries(label, *diff_args), threshold_bytes)


def resolve_commit(revision: str) -> str:
    return (
        git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode("ascii")
        .strip()
    )


def scan_range(base: str, head: str, threshold_bytes: int) -> tuple[int, list[tuple[str, str, int]]]:
    head_sha = resolve_commit(head)
    if base.strip("0") == "":
        rev = head_sha
    else:
        rev = f"{resolve_commit(base)}..{head_sha}"
    commits = git("rev-list", "--reverse", "--parents", rev, "--").splitlines()
    entries: list[tuple[str, str, bytes]] = []
    for entry in commits:
        commit, *parents = entry.decode("ascii").split()
        label = commit[:12]
        entries.extend(
            collect_diff_entries(
                label,
                "diff-tree",
                "-r",
                "--root",
                "--no-commit-id",
                *parents[:1],
                commit,
            )
        )
    return len(commits), filter_oversized(entries, threshold_bytes)


def scan_paths(paths: list[str], threshold_bytes: int) -> list[tuple[str, str, int]]:
    findings: list[tuple[str, str, int]] = []
    for raw_path in paths:
        target = Path(raw_path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {raw_path}")
        if target.is_file():
            size = target.stat().st_size
            if size > threshold_bytes:
                findings.append(("worktree", str(target), size))
        elif target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d != ".git")
                for name in sorted(files):
                    fpath = Path(root) / name
                    if fpath.is_symlink():
                        continue
                    size = fpath.stat().st_size
                    if size > threshold_bytes:
                        findings.append(("worktree", str(fpath), size))
    return findings


def install_pre_commit_hook(max_mib: float) -> int:
    try:
        hooks_path = git("config", "--get", "core.hooksPath").decode("utf-8").strip()
    except subprocess.CalledProcessError:
        hooks_path = ""

    snippet = (
        f'python3 -I -B "$(git rev-parse --show-toplevel)/scripts/check_large_blobs.py" '
        f"--staged --max-mib {max_mib:g}"
    )

    if hooks_path:
        print(
            f"[large-blobs] core.hooksPath is already configured ({hooks_path!r}).\n"
            f"[large-blobs] Add this line to your existing pre-commit hook instead:\n"
            f"    {snippet}",
            file=sys.stderr,
        )
        return 1

    common_dir = Path(git("rev-parse", "--git-common-dir").decode("utf-8").strip())
    hooks_dir = common_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_file = hooks_dir / "pre-commit"

    if hook_file.exists():
        existing = hook_file.read_text(encoding="utf-8", errors="replace")
        if HOOK_MARKER not in existing:
            print(
                f"[large-blobs] Existing unmanaged pre-commit hook found at {hook_file}.\n"
                f"[large-blobs] Leaving it untouched. Add this line manually:\n"
                f"    {snippet}",
                file=sys.stderr,
            )
            return 1

    hook_content = (
        "#!/usr/bin/env sh\n"
        f"{HOOK_MARKER}\n"
        "set -eu\n"
        'ROOT="$(git rev-parse --show-toplevel)"\n'
        'if [ -f "$ROOT/scripts/check_large_blobs.py" ]; then\n'
        f'  exec python3 -I -B "$ROOT/scripts/check_large_blobs.py" --staged --max-mib {max_mib:g}\n'
        "fi\n"
    )
    hook_file.write_text(hook_content, encoding="utf-8")
    current_mode = hook_file.stat().st_mode
    hook_file.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[large-blobs] Installed pre-commit hook (threshold: {max_mib:g} MiB).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--staged",
        action="store_true",
        help="Check staged added/modified blobs in the Git index (default).",
    )
    modes.add_argument(
        "--range",
        nargs=2,
        metavar=("BASE", "HEAD"),
        help="Check blobs newly introduced across commits in BASE..HEAD.",
    )
    modes.add_argument(
        "--paths",
        nargs="+",
        metavar="PATH",
        help="Check working-tree files or directories before staging.",
    )
    modes.add_argument(
        "--install-hook",
        action="store_true",
        help="Install a local Git pre-commit hook without clobbering existing hooks.",
    )
    parser.add_argument(
        "--max-mib",
        type=float,
        default=DEFAULT_MAX_MIB,
        help=f"Maximum allowed blob size in MiB (default: {DEFAULT_MAX_MIB:g}).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Report oversized blobs as warnings and exit 0.",
    )
    args = parser.parse_args(argv)

    if args.max_mib <= 0:
        print("[large-blobs] --max-mib must be positive.", file=sys.stderr)
        return 2

    if args.install_hook:
        return install_pre_commit_hook(args.max_mib)

    threshold_bytes = int(args.max_mib * BYTES_PER_MIB)
    warn_only = args.warn_only or os.environ.get("ALLOW_LARGE_BLOBS") == "1"

    try:
        if args.range is not None:
            commit_count, findings = scan_range(args.range[0], args.range[1], threshold_bytes)
            scope_note = f"{commit_count} commit(s) in {args.range[0]}..{args.range[1]}"
        elif args.paths is not None:
            findings = scan_paths(args.paths, threshold_bytes)
            scope_note = f"{len(args.paths)} path(s)"
        else:
            findings = scan_diff_raw("staged", threshold_bytes, "diff", "--cached")
            scope_note = "staged index"
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"[large-blobs] Error: {exc}", file=sys.stderr)
        return 2

    if not findings:
        print(
            f"[large-blobs] OK: 0 files > {args.max_mib:g} MiB ({scope_note})."
        )
        return 0

    for label, path, size in findings:
        print(
            f"[large-blobs] {label}: {path} ({format_mib(size)} > {args.max_mib:g} MiB)",
            file=sys.stderr,
        )

    print(
        f"[large-blobs] Found {len(findings)} file(s) exceeding {args.max_mib:g} MiB.\n"
        "[large-blobs] Policy: keep <= 10 MiB raw receipts in Git; publish heavy > 10 MiB\n"
        "[large-blobs] binary archives (.npz/.zip/.gz) externally (GitHub Releases / Zenodo /\n"
        "[large-blobs] Hugging Face) with exact SHA-256 + URL in manifest.json / receipts.sha256.\n"
        "[large-blobs] To override intentionally for one commit, run with ALLOW_LARGE_BLOBS=1.",
        file=sys.stderr,
    )
    return 0 if warn_only else 1


if __name__ == "__main__":
    sys.exit(main())

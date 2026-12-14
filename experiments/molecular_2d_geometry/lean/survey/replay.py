"""Verify the recorded checks. --live repeats Lean and gen_views from prebuilt imports."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_upstream import (ALLOWED, CORE, FOUNDATION, ROOT, check_pin, dependencies, lean,
                            require, sha)

RUNG24 = '51563dcceec7d0ead0d256b61455e2529a331a12'
MAIN = '4072ca68fed609c3ad631275e463f06c660c6fc1'


def core_names(body):
    """Read the #print commands within the namespaces used on the pinned branch."""
    ns, names = [], []
    for line in body.splitlines():
        if line.startswith('namespace '):
            ns.append(line.split()[1])
        if line.startswith('end ') and ns and line.split()[1] == ns[-1]:
            ns.pop()
        if line.startswith('#print axioms '):
            name = line.split()[2]
            names.append(name if name.startswith('Foundation.') else '.'.join(ns + [name]))
    return names


def public(core):
    files = {}
    for path in sorted((core / 'lean').glob('*.lean')):
        names = core_names(path.read_text())
        if names:
            files[path.stem] = names
    names = {n for group in files.values() for n in group}
    # Core's verify script elaborates Observability without emitting an object.
    imports = ''.join(f'import {m}\n' for m in files if m != 'Observability')
    body = (core / 'lean/Observability.lean').read_text()
    checks = ''.join(f'#print axioms {n}\n' for n in sorted(names)
                     if n not in files['Observability'])
    return imports + body + '\n' + checks, names


def companions(core):
    """One combined source check. Preserve each body's namespaces and proof commands."""
    folders = ('examples', 'production', 'transport', 'self')
    remaining = {p.stem: p for d in folders for p in sorted((core / d).glob('*.lean'))}
    modules = set(remaining)
    imports, blocks, names = set(), [], set()
    pattern = r'^import (\S+)'
    while remaining:
        module = next(n for n, p in remaining.items()
                      if not set(re.findall(pattern, p.read_text(), re.M)) & remaining.keys())
        body = remaining.pop(module).read_text()
        names.update(core_names(body))
        imports.update(set(re.findall(pattern, body, re.M)) - modules)
        blocks.append(re.sub(pattern, '', body, flags=re.M))
    return ''.join(f'import {m}\n' for m in sorted(imports)) + '\n'.join(blocks), names


def rank():
    body = (HERE / 'Rank.lean').read_text()
    names = ['Molecular2D.' + n for n in re.findall(r'^theorem (\w+)', body, re.M)]
    return body + '\n' + ''.join(f'#print axioms {n}\n' for n in names), set(names)


def registry(f):
    # gen_views writes relative outputs. Run in scratch space, never in Foundation.
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        (work / 'generated').mkdir()
        for name in ('AXIOM_ALLOWLIST.txt', 'lean-toolchain'):
            shutil.copy(f / name, work)
        paths = [f / '.lake/build/lib/lean', *sorted(f.glob('.lake/packages/*/.lake/build/lib/lean'))]
        sysroot = subprocess.check_output(['lean', '--print-prefix'], cwd=f, text=True).strip()
        env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, paths)), LEAN_SYSROOT=sysroot)
        subprocess.run([f / '.lake/build/bin/gen_views'], cwd=work, env=env, check=True)
        for name in ('registry.yaml', 'bridge_audit.json'):
            require(sha(work / 'generated' / name) == sha(f / 'generated' / name), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--older-registries', action='store_true',
                        help='Regenerate the two earlier registries as well')
    parser.add_argument('--rung23', type=Path, default=ROOT.parent / 'wt-foundation-rung23')
    parser.add_argument('--rung24', type=Path,
                        default=ROOT.parent.parent / 'coherence-worktrees/wt-foundation-rung24')
    parser.add_argument('--core', type=Path, default=ROOT.parent / 'wt-organism-bridge')
    parser.add_argument('--core-foundation', type=Path, default=ROOT.parent / 'foundation')
    args = parser.parse_args()
    f, c, cf = [x.resolve() for x in (args.rung24, args.core, args.core_foundation)]
    pins = [(f, RUNG24), (cf, (c / 'foundation.rev').read_text().strip())]
    if args.older_registries:
        pins.append((args.rung23.resolve(), FOUNDATION))
    for path, pin in pins:
        check_pin(path, pin, ['Foundation', 'Foundation.lean', 'generated/registry.yaml',
                              'generated/bridge_audit.json', 'lean-toolchain', 'lake-manifest.json',
                              'AXIOM_ALLOWLIST.txt', 'Tools/GenViews.lean'])
    check_pin(c, CORE, ['lean', 'architecture.json', 'tools/check_axioms.py', 'foundation.rev',
                        'examples', 'production', 'self', 'transport', 'lean-toolchain'])
    # The branch adds Lean files to main. All pre-existing sources must be identical.
    subprocess.run(['git', 'diff', '--exit-code', '--quiet', '--diff-filter=a', MAIN, CORE,
                    '--', '*.lean'], cwd=c, check=True)
    for line in (HERE / 'receipts.sha256').read_text().splitlines():
        digest, path = line.split()
        require(sha(HERE / path) == digest, path)
    subprocess.run([sys.executable, '-B', 'tools/check_axioms.py', HERE / 'core.txt'],
                   cwd=c, check=True)
    for stem, (source, names), cwd, lib in [('core', public(c), c, cf),
                                            ('companions', companions(c), c, cf),
                                            ('rank', rank(), f, f)]:
        log = (HERE / (stem + '.txt')).read_text()
        recorded = dependencies(log)
        require(recorded.keys() == names and 'error:' not in log and 'warning:' not in log
                and all(set(basis) <= ALLOWED for basis in recorded.values()), stem)
        if args.live:
            require(lean(cwd, lib, source, names) == recorded, stem)
        print('PASS', stem, len(names))
    if args.live:
        registry(f)
    if args.older_registries:
        registry(cf)
        registry(args.rung23.resolve())


if __name__ == '__main__':
    main()

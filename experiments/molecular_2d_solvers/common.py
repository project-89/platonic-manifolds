"""Shared split, voting, measurement and paired accounting for M2D-03."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import scipy
from scipy.spatial.distance import pdist

from experiments.molecular_2d_geometry.experiment import baseline, normalize, split
from experiments.molecular_2d_geometry.representations import (
    BASE, D, N, POOLS, ROOT, features, kernel, source)
from experiments.molecular_2d_scaling.analyze import weights, sensitivity

PARENT = ROOT / 'results/molecular_2d_geometry'
INPUTS = ('e7c', 'atom_pairs')
TASKS = [(f, r, name) for f in range(source.FOLDS) for r in range(source.DRAWS)
         for name in INPUTS]


def checked(path):
    for line in path.read_text().splitlines():
        expected, rel = line.split()
        if sha256((path.parent / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input mismatch {rel}')
    return sha256(path.read_bytes()).hexdigest()


def weighted(sim, y):
    """Historical knn10_predict_from_sim including its argpartition and tie conventions."""
    rows = np.arange(len(sim))
    top = np.argpartition(-sim, 9, axis=1)[:, :10]
    votes = np.zeros((len(sim), int(y.max()) + 1))
    for j in top.T:
        votes[rows, y[j]] += np.maximum(sim[rows, j], 1.e-6)
    return votes.argmax(1)


def vote(sim, y, direct, *, detail=False):
    if not np.isfinite(sim).all():
        raise ValueError('Nonfinite score')
    ordered = np.argsort(-sim, axis=1, kind='stable')[:, :11]
    top = ordered[:, :10]
    last = np.take_along_axis(sim, ordered[:, 9:], axis=1)
    labels = y[top]
    counts = (labels[:, :, None] == labels[:, None, :]).sum(2)
    out = dict(pred=labels[np.arange(len(sim)), counts.argmax(1)].tolist(),
               weighted=weighted(sim, y).tolist(),
               retained=(top[:, :, None] == direct[:, None, :]).sum((1, 2)).tolist(),
               tie=(last[:, 0] == last[:, 1]).tolist())
    if detail:
        out.update(top=top.tolist(), reversed=baseline.predict(sim[:, ::-1], y[::-1]).tolist())
    return out


def rms(x):
    v = np.linalg.norm(x) / np.sqrt(len(x))
    if not v > 0:
        raise ValueError('No chart signal')
    return x / v


def recovery(chart, target):
    """Training-only unit-gain lower bound from Core, restricting c to pair contrasts."""
    x = pdist(rms(chart))
    y = pdist(rms(target))
    i = int(np.argmax(y - x))
    a, b = np.triu_indices(len(chart), 1)
    return dict(pair=[int(a[i]), int(b[i])], dx=float(x[i]), dy=float(y[i]),
                lower=float(max(0, y[i] - x[i]) / np.sqrt(2)))


def start(meta, inputs, evaluate, out):
    global DATA
    DATA = meta, inputs, evaluate, out


def filename(fold, draw, name):
    return f'f{fold}d{draw}_{name}.json.gz'


def run(task):
    meta, inputs, evaluate, out = DATA
    f, r, name = task
    tr, te, seed = split(meta, f, r)
    sim = kernel(inputs, name, tr, te)
    if np.any(sim.sum(1) <= 0) or np.any(np.diag(sim)):
        raise ValueError('Empty neighborhood or self edge')
    begin = time.perf_counter()
    data = evaluate(sim, np.asarray(meta['labels'])[tr], seed)
    payload = dict(fold=f, draw=r, name=name, seed=seed, train=tr.tolist(),
                   test=te.tolist(), **data)
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(',', ':'))
    with (out / filename(*task)).open('xb') as fp:
        with gzip.GzipFile(filename='', fileobj=fp, mode='wb', mtime=0, compresslevel=4) as z:
            z.write(raw.encode())
    print(json.dumps(dict(task=task, seconds=time.perf_counter()-begin,
                          peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)


def measure(stage, evaluate, **params):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()

    if git('status', '--porcelain') or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit('Use a clean checkout and fresh external output directory')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'MKL_NUM_THREADS'):
        if os.environ.get(key) != '1':
            raise SystemExit(f'Set {key}=1')
    args.out.mkdir(parents=True, exist_ok=False)
    lock = dict(commit=git('rev-parse', 'HEAD'), tree=git('rev-parse', 'HEAD^{tree}'),
                inputs=sha256((source.HERE / 'inputs.sha256').read_bytes()).hexdigest(),
                scaling=checked(BASE / 'receipts.sha256'), geometry=checked(PARENT / 'receipts.sha256'),
                study=stage, tasks=TASKS, pools=POOLS, n=N, **params)
    baseline.write(args.out / 'lock.json', lock)
    meta, inputs, info = features()
    if not np.array_equal(meta['folds'], source.grouped_folds(meta['groups'])):
        raise ValueError('Structure split changed')
    info.update(tier=baseline.TIER, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__,
                pre_run_bundle_sha256=sha256((args.out/'lock.json').read_bytes()).hexdigest())
    baseline.write(args.out/'environment.json', info)
    with ProcessPoolExecutor(args.workers, initializer=start,
                             initargs=(meta, inputs, evaluate, args.out)) as pool:
        list(pool.map(run, TASKS))


def records(path, stage):
    lock = (path/'lock.json').read_bytes()
    info = json.loads((path/'environment.json').read_bytes())
    if (info['pre_run_bundle_sha256'] != sha256(lock).hexdigest()
            or json.loads(lock)['study'] != stage):
        raise ValueError('Run lock mismatch')
    meta = json.loads((BASE/'raw/cohort.json').read_bytes())
    for f, r, name in TASKS:
        item = json.loads(gzip.decompress((path / filename(f, r, name)).read_bytes()))
        tr, te, seed = split(meta, f, r)
        if (f, r, name, tr.tolist(), te.tolist(), seed) != tuple(
                item[k] for k in ('fold','draw','name','train','test','seed')):
            raise ValueError('Split mismatch')
        prior = json.loads((PARENT / f'raw/fold{f}_draw{r}.json').read_bytes())
        yield meta, name, r, te, item, prior['methods'][name]['readouts']


class Scores:
    """Keep all queries including absent classes. Draws share the same held-out rows."""
    def __init__(self, meta):
        self.y = np.asarray(meta['labels'])
        self.groups = np.asarray(meta['groups'])
        self.w = weights(self.y, np.ones(len(self.y), bool))
        self.strict = weights(self.y, np.asarray(meta['strict']))
        self.rows = {}

    def add(self, key, draw, te, row):
        if key not in self.rows:
            self.rows[key] = {k: np.full((source.DRAWS, len(self.y)), np.nan)
                              for k in ('pred', 'weighted', 'retained', 'tie')}
        for k, array in self.rows[key].items():
            if np.shape(row[k]) != te.shape:
                raise ValueError(f'Missing queries {key}/{k}')
            array[draw, te] = row[k]

    def summary(self, pairs):
        overview, contrasts = {}, {}
        for name, arrays in self.rows.items():
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise ValueError(f'Incomplete readouts {name}')
            outcome = arrays['pred'] == self.y
            draws = outcome @ self.w
            overview[name] = dict(macro=draws.mean(), draws=draws.tolist(),
                                  strict=(outcome @ self.strict).mean(),
                                  weighted=((arrays['weighted'] == self.y) @ self.w).mean(),
                                  retention=arrays['retained'].mean()/10, tied=arrays['tie'].mean())
        for title, a, b in pairs:
            contrasts[title] = ((self.rows[a]['pred'] == self.y).mean(0) -
                                (self.rows[b]['pred'] == self.y).mean(0))
        return dict(scores=overview, paired=sensitivity(self.groups, self.w, contrasts))


def analyze(summarize):
    ap = argparse.ArgumentParser()
    ap.add_argument('path', type=Path)
    print(json.dumps(summarize(ap.parse_args().path), indent=2, sort_keys=True, allow_nan=False))

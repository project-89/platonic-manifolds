"""Reconstruct M2D-03B outcomes and separate non-replayable runtime comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import common as c, solver as s


def pairs(m):
    direct = m+'/direct'
    for key in s.chart_keys(s.STEPS):
        arm = m+'/'+key+'/'
        yield arm+'angular-direct', arm+'angular', direct
        yield arm+'joint-direct', arm+'joint', direct
        yield arm+'joint-angular', arm+'joint', arm+'angular'
        yield arm+'radial-angular', arm+'radial', arm+'angular'
    for obj in s.OBJECTIVES:
        for cap in s.STEPS:
            for mode in ('angular', 'joint'):
                suffix = f'/{cap}/{mode}'
                prefix = m+'/'+obj+'/'
                yield (prefix+'lbfgs-gradient'+suffix, prefix+'lbfgs'+suffix,
                       prefix+'gradient'+suffix)
        for method in s.SOLVERS:
            prefix = f'{m}/{obj}/{method}/'
            yield prefix+'long-short', prefix+'400/angular', prefix+'100/angular'
    for method in s.SOLVERS:
        suffix = '/'+method+'/400/angular'
        yield m+'/p1-p05'+suffix, m+'/capital1'+suffix, m+'/capital05'+suffix


def summarize(path):
    tables = {}
    keys = s.chart_keys(s.STEPS)
    for meta, name, r, te, rec, old in c.records(path, s.STAGE):
        if name not in tables:
            tables[name] = c.Scores(meta), {key: [] for key in keys}
        score, charts = tables[name]
        for key in keys:
            fit = rec['diagnostics'][key]
            if (len(fit['radius']) != len(te)+c.N or not np.isfinite(fit['radius']).all()
                    or not np.isfinite(fit['recovery']['lower'])):
                raise ValueError('Invalid chart')
            charts[key].append(fit)
        for m in map(str, c.POOLS):
            arms = rec['pools'][m]
            if arms['direct']['pred'] != old[m]['direct']['pred']:
                raise ValueError('Baseline mismatch')
            score.add(m+'/direct', r, te, arms['direct'])
            for key in keys:
                for mode in s.READS:
                    a = key+'/'+mode
                    score.add(m+'/'+a, r, te, arms[a])
    result = dict(tier=c.baseline.TIER, study=s.STAGE, inputs={})
    for name, (score, charts) in tables.items():
        out = score.summary([p for m in c.POOLS for p in pairs(str(m))])
        out['fits'] = {}
        for key, cases in charts.items():
            info = dict(n=len(cases), stops=dict(Counter(x['stop'] for x in cases)),
                        median_floor=np.median([x['recovery']['lower'] for x in cases]),
                        zeros=sum(x['radius'].count(0.) for x in cases))
            for field in ('gradient','raw_gradient','iterations','evaluations','rank',
                          'chart_rank','pr','objective','relaxed_gap'):
                if field in cases[0]:
                    info['median_'+field] = np.median([d[field] for d in cases])
            if 'cutoff_tie' in cases[0]:
                info['cutoff_ties'] = sum(x['cutoff_tie'] for x in cases)
            out['fits'][key] = info
        result['inputs'][name] = out
    return result


def timing(path, clocks):
    """Last accepted objective under the smaller of two measured solver budgets."""
    stats = {}
    for _, name, _, _, rec, _ in c.records(path, s.STAGE):
        clock = json.loads((clocks / rec['clock_name']).read_bytes())
        stats.setdefault(name+'/spectral_seconds', []).append(clock['eigh_and_filters'])
        for obj in s.OBJECTIVES:
            keys = [obj+'/'+method for method in s.SOLVERS]
            budget = min(clock[k]['elapsed']['400'] for k in keys)
            prefix = name+'/'+obj+'/'
            end = []
            for method, key in zip(s.SOLVERS, keys):
                elapsed = clock[key]['elapsed']['400']
                diag = rec['diagnostics'][key+'/400']
                history = clock[key]['path']
                if (history[-1][3] != diag['objective'] or history[-1][4] != diag['gradient']
                        or history[-1][1] != diag['iterations']):
                    raise ValueError('Clock/trajectory mismatch')
                available = [x for x in history if x[0] <= budget]
                end.append(available[-1] if available else None)
                stats.setdefault(prefix+method+'/seconds', []).append(elapsed)
                stats.setdefault(prefix+method+'/ms_per_eval', []).append(
                    1000 * elapsed / diag['evaluations'])
            if None not in end:
                for method, state in zip(s.SOLVERS, end):
                    stats.setdefault(prefix+method+'/matched_gradient', []).append(state[4])
                stats.setdefault(prefix+'matched_seconds', []).append(budget)
                stats.setdefault(prefix+'matched_objective_delta', []).append(end[1][3]-end[0][3])
    return {k:dict(n=len(v), median=float(np.median(v)), positive=int((np.array(v)>0).sum()))
            for k,v in stats.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', type=Path)
    ap.add_argument('--clocks', type=Path)
    args = ap.parse_args()
    report = timing(args.path,args.clocks) if args.clocks else summarize(args.path)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))

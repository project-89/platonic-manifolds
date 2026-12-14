"""M2D-03A. Direct evidence in a self-excluded profile vote."""
import numpy as np
from experiments.molecular_2d_geometry.representations import blocks
from . import common as c

STAGE = 'M2D-03A'
ARMS = ('direct', 'profile', 'combined', 'permuted', 'sparse', 'reverse_graph')


def adverse(profile, q, refs, top):
    """One-coordinate counterfactual per original neighbor. Re-rank with stable ties."""
    rows = np.arange(len(q))
    earlier = np.arange(profile.shape[1])[None, :]
    before, after = [], []
    for i in top.T:
        own = profile[rows, i, None]
        if np.any(refs[i, i]):
            raise ValueError('Nonzero reference diagonal')
        masked = profile - q[rows, i, None] * refs[:, i].T
        for score, buf in ((profile, before), (masked, after)):
            rank = ((score > own) | ((score == own) & (earlier < i[:, None]))).sum(1)
            buf.append(rank)
    return np.stack(before, axis=1), np.stack(after, axis=1)


def evaluate(sim, labels, seed):
    n = len(labels)
    unit = c.normalize(sim)
    q, refs = unit[n:], unit[:n]
    alpha = float(refs.max())
    profile = q @ refs.T
    sparse = blocks(sim)[1]
    reversed_edges = blocks(sim[:, ::-1])[1][:, ::-1].copy()
    affected = (sparse != reversed_edges).any(1)
    boundary = np.partition(-sim, (24, 25), axis=1)[:, 24:26]
    tied = boundary[:, 0] == boundary[:, 1]
    if (affected & ~tied).any():
        raise ValueError('Non-tie change during reindexing')
    graphs = {}
    for key, arr in [('sparse', sparse), ('reverse_graph', reversed_edges)]:
        v = c.normalize(arr)
        graphs[key] = v[n:] @ v[:n].T
    out = {}
    for m in c.POOLS:
        perm = np.random.default_rng([seed, m, 3]).permutation(m)
        direct = sim[n:, :m]
        top = np.argsort(-direct, kind='stable', axis=1)[:, :10]
        dense = profile[:, :m]
        matrices = dict(direct=direct, profile=dense, combined=dense + alpha*q[:, :m],
                        permuted=dense + alpha*q[:, perm], **graphs)
        rows = {key: c.vote(matrix[:, :m], labels[:m], top, detail=True)
                for key, matrix in matrices.items()}
        before, masked = adverse(dense, q, refs[:m], top)
        if (masked > before).any():
            raise ValueError('Masking increased rank index')
        out[str(m)] = dict(scores=rows, permutation=perm.tolist(),
                           rank=before.tolist(), masked_rank=masked.tolist())
    return dict(pools=out, alpha=alpha, edge_tie=tied.tolist(), edge_changed=affected.tolist(),
                recovery=c.recovery(refs, sim[:n]))


def summarize(path):
    by = {}
    for meta, name, r, te, item, old in c.records(path, STAGE):
        if name not in by:
            by[name] = (c.Scores(meta), [], {str(m): [] for m in c.POOLS})
        scores, fits, pools = by[name]
        fits.append(item)
        for m, blocks_ in pools.items():
            block = item['pools'][m]
            blocks_.append(block)
            for key in ARMS:
                row = block['scores'][key]
                scores.add(m+'/'+key, r, te, row)
                if key in ('direct','profile','sparse'):
                    parent = old[m]['dense' if key == 'profile' else key]
                    if row['pred'] != parent['pred'] or row['retained'] != parent['retained']:
                        raise ValueError('M2D-02 divergence')
    summary = dict(study=STAGE, tier=c.baseline.TIER, inputs={})
    for name, (scores, fits, pools) in by.items():
        compare = [('profile','direct'), ('combined','profile'), ('combined','direct'),
                   ('combined','permuted'), ('permuted','profile'), ('reverse_graph','sparse')]
        table = scores.summary([(f'{m}/{a}-{b}', m+'/'+a, m+'/'+b)
                                for m in pools for a, b in compare])
        table.update(median_alpha=np.median([x['alpha'] for x in fits]),
                     median_floor=np.median([x['recovery']['lower'] for x in fits]),
                     edge_ties=np.mean(np.concatenate([x['edge_tie'] for x in fits])),
                     support_changes=np.mean(np.concatenate([x['edge_changed'] for x in fits])),
                     diagnostics={})
        for m, blocks_ in pools.items():
            ranks = np.concatenate([x['rank'] for x in blocks_])
            masked = np.concatenate([x['masked_rank'] for x in blocks_])
            lost = int((ranks >= 10).sum())
            restored = int(((ranks >= 10) & (masked < 10)).sum())
            def col(arm, field='pred'):
                return np.concatenate([x['scores'][arm][field] for x in blocks_])
            table['diagnostics'][m] = dict(
                voters=int(ranks.size), lost=lost, masked_return=restored,
                reversed_order_flips={k: int((col(k)!=col(k,'reversed')).sum()) for k in ARMS},
                graph_flips=int((col('sparse') != col('reverse_graph')).sum()),
                query_count=len(ranks))
        summary['inputs'][name] = table
    return summary


if __name__ == '__main__':
    c.measure(STAGE, evaluate, arms=ARMS)

"""Score the two-by-two tables. Every resample carries all arms and recipients."""
import numpy as np

TOL=1e-6


def metrics(scores):
    a,b=(scores[...,0]-scores[...,1]).transpose(-1,*range(scores.ndim-2))
    contrast=a-b
    return dict(credit=.5+.5*((contrast>TOL).astype(float)-(contrast< -TOL)),
                contrast=contrast,correct=(a>TOL)&(b< -TOL),reverse=(a< -TOL)&(b>TOL))


def read(data):
    lengths=data["lengths"]
    logp=data["token_logp"]
    if logp.shape!=(*data["arms"].shape,len(lengths),2,2,int(lengths.max())):
        raise ValueError("Shape")
    if not np.isfinite(logp).all() or not (lengths>0).all():
        raise ValueError("Invalid scores")
    scores=logp.sum(axis=-1,dtype=float)/lengths[None,:,None,:]
    return scores,metrics(scores)


def interval(values,boot):
    low,high=np.quantile(values[boot].mean(1),[.025,.975])
    return dict(mean=float(values.mean()),low=float(low),high=float(high))


def gate(rows,gaps):
    def calibrated(arm):
        row=rows[arm]
        return row["low"]>.5 and sum(x["mean"]>.5 for x in row["models"].values())>=2
    native=calibrated("native")
    direct=calibrated("live")
    negative=all(gaps[x]["low"]>0 for x in ("shuffle","random_donor"))
    primary=bool(native and direct and negative)
    return dict(site=bool(native),direct=bool(direct),negatives=negative,primary=primary,
                incremental=primary and all(gaps[x]["low"]>0 for x in ("fixed","fp")))


if __name__=="__main__":
    table=np.array([[[4.,2.],[1.,3.]],[[3,2],[4,2]],[[2,1],[2,1]],[[2,1],[1.5,1]]])
    expected=metrics(table)
    assert np.array_equal(expected["credit"],[1,0,.5,1])
    assert np.array_equal(expected["correct"],[1,0,0,0])
    assert np.array_equal(metrics(table[:,::-1])["credit"],1-expected["credit"])
    assert np.array_equal(metrics(table+[[10,11],[20,21]])["contrast"],expected["contrast"])
    assert np.array_equal(metrics(table[None])["contrast"][0],expected["contrast"])
    print("PASS donor assignments, swaps, offsets, ties and strict reversals")

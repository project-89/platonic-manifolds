import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from experiments.molecular_2d_crosswidth import build,score,selection
from experiments.molecular_2d_matrix.views import unit


def test_rowwise_packing():
    rng = np.random.default_rng(12)
    u = rng.normal(size=(211,32))
    s = np.linspace(10.,1.,32)
    vt = rng.normal(size=(32,211))
    whole = build.l5.pack(u,s,vt,64)
    chunks = [build.l5.pack(u[q],s,vt[:,q],64) for q in np.array_split(np.arange(len(u)),7)]
    np.testing.assert_array_equal(whole,np.vstack(chunks))
    prefix = score.table(whole,16)
    left,right = np.hsplit(whole.astype(float),2)
    np.testing.assert_allclose(prefix,np.hstack([unit(left[:,:8]),unit(right[:,:8])])/np.sqrt(2))


def test_projected_candidates_are_separate():
    rng = np.random.default_rng(7)
    v = unit(rng.random((60,8)))
    q = unit(rng.random((18,8)))
    y = np.vstack([v,q[::-1],q])
    chart = score.physical_chart(v,np.tile(q,(2,1)),np.tile(q,(2,1)),8)
    tasks = [(chart,np.arange(60),np.arange(60,len(y)),8,("other","same"),np.tile(q,(2,1)))]
    out,_ = score.readout(tasks,csr_matrix(y),None)
    assert np.all(out["same"][0,:,0]==0)
    assert np.all(out["other"][0,:,0]>0)


def test_reviews_complete():
    for name,size in (("wiki",333),("editor",196)):
        a,b = [json.loads((Path(selection.HERE)/f"{name}_{v}.json").read_text()) for v in "ab"]
        assert set(a)==set(b) and len(a)==size
        assert all(x.strip() for x in [*a.values(),*b.values()])


def test_editorial_consensus_and_deduplication(tmp_path,monkeypatch):
    monkeypatch.setattr(selection,"HERE",tmp_path)
    rows = [dict(cid=i,ik=str(i),key="k"+str(i),scaffold=str(i//2),
                 ncit="a"+str(i),chebi="b"+str(i)) for i in range(6)]
    a = {str(i):"fact" for i in range(6)}
    (tmp_path/"editor_a.json").write_text(json.dumps(a))
    a.update({"4":"LEAK","5":"-"})
    (tmp_path/"editor_b.json").write_text(json.dumps(a))
    ids,record = selection.choose(rows,"ncit","cid",set(),{"1"},set())
    assert len(ids)==1 and ids[0]<2
    assert record["both_positive"]==4 and record["name_or_garbled"]==1


def test_one_observation_per_editorial_molecule():
    from experiments.molecular_2d_crosswidth.analyze import compare
    x = np.zeros((2,2,45))
    x[:,0] = 1.
    # Each case succeeds in one of two directions, consistently in both draws.
    a = compare(x,np.zeros_like(x),False)
    assert a["n"]==45 and a["interval"]==[.5,.5] and not a["passes"]
    assert a["better"]==45
    e = compare(x,np.zeros_like(x),True)
    assert e["n"]==90 and e["better"]==45 and e["tied"]==45


def test_count_control_is_paired_in_both_draws():
    from experiments.molecular_2d_crosswidth.analyze import compare
    x = np.ones((2,2,40))
    y = np.zeros((1,2,40))
    y[...,::2] = 1
    v = compare(x,y,False)
    assert v["passes"] and v["gain"]==.5 and v["better"]==20
    assert v["draw_by_direction"]==[[.5,.5],[.5,.5]]

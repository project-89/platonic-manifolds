"""R-U8. One transverse response plus one independent measurement of local restoring strength."""
from pathlib import Path

import numpy as np

from ..turn_code import study as u
from ..living.run import digest, read
from ..living.study import require

rot = u.rot
WAITS = (8, 18, 36, 50, 64, 72, 76, 78, 80, 84, 104, 136, 168, 184)
SEED = 96808
ROOT = Path(__file__).resolve().parents[3]
PREV = Path("results/geometry_of_number/turn_code/run")
RECEIPT = "f829c5d29a577d750171d6ad925cfd2a00f4c4de536dfc78d0afe68603a51316"
INPUTS = ["receipts.sha256","design.npz"]+[f"live_natural_{w}.npz" for w in u.WAITS]


def weights(L, sites):
    """Readout units. For uniform bonds the restoring scalar equals their common value."""
    h = L[2][:,sites].T
    return h*np.sin(rot.PROBE*h)


def restore(L, sites, k):
    q0 = rot.initial(len(k),L[2].shape[1])
    q = rot.pulse(q0,sites,1,rot.PROBE)
    v = rot.rhs(L,q,k)[0][np.arange(len(k)),sites]
    force = np.sin(rot.PROBE)*v[:,0]-np.cos(rot.PROBE)*v[:,1]
    return dict(force=force, tangent=v, cost=rot.capital(L,q,k)-rot.capital(L,q0,k))


def design():
    root = ROOT/PREV
    file = root/INPUTS[0]
    require(digest(file.read_bytes())==RECEIPT,"R-U7 manifest")
    hashes = {name:h for h,name in (line.split() for line in file.read_text().splitlines())}
    for name in INPUTS[1:]:
        require(digest((root/name).read_bytes())==hashes[name],name)
    old = read(root,"design")
    require(old["waits"].tolist()==list(u.WAITS) and
            set(WAITS).isdisjoint([0,32,*u.WAITS]),"time split")
    require(old["patterns"].tolist()==[list(p) for p in u.PATTERNS],"calibration order")
    # Use only cue zero of the positive early-only development history.
    L = rot.layout(old["table"])
    index = u.PATTERNS.index((1,0))
    first = old["sites"][:1,0]
    cal = []
    for w in u.WAITS:
        trial = read(root,f"live_natural_{w}")
        k = trial["K"][-1,index:index+1]
        z = restore(L,first,k)["force"][0]/weights(L,first).sum()
        a = trial["v"][index,old["sites"][0,2]]/u.SCALE
        cal.append([z,a])
    cal = np.array(cal)
    require(np.all(np.diff(cal[:,0])>0) and np.all(np.diff(cal[:,1])<0) and cal.min()>0,"calibration")
    world = u.tables.make(16,SEED)
    sites = world["ids"][[[1,6,7],[2,9,11],[3,13,14]]]
    require(np.array_equal(world["xor"][tuple(sites[:,:2].T)],sites[:,2]),"closure")
    return dict(table=world["xor"], sites=sites, patterns=np.array(u.PATTERNS),
                waits=np.array(WAITS), knots=cal, fixed=old["calibration"])


def prefix(data,mode):
    sites = data["sites"]
    n = len(data["table"])
    refine = 2 if mode=="fine" else 1
    live = mode in ("live","fine")
    L = rot.layout(data["table"])
    k = np.full((len(sites)*3,n*n),2. if mode=="double" else 1.)
    saved = u.slot(L,np.repeat(sites,3,axis=0),np.tile([1,-1,0],len(sites)),k,float(live),refine)
    k = saved["K"][-1]
    prev = 0
    for w in (WAITS if live else WAITS[:1]):
        if live:
            k = u.idle(k,w-prev,n,refine)
        saved[f"wait_{w}"] = k
        saved[f"F_{w}"] = rot.capital(L,saved["q"][-1],k)
        prev = w
    return saved


def measure(L,sites,k):
    # Every probe starts at the same reset. Compare opposite orders of reading.
    saved = k.copy()
    a,b = k.copy(),k.copy()
    first = u.probe(L,sites,a)
    other = restore(L,sites[:,0],b)
    reverse = restore(L,sites[:,0],a)
    repeat = u.probe(L,sites,b)
    require(all(np.array_equal(x,saved) for x in (a,b,k)),"read mutation")
    require(all(np.array_equal(x[name],y[name]) for x,y in [(first,repeat),(other,reverse)]
                for name in x),"read order")
    return dict(**first,**other, repeat=repeat["v"])


def finish(data,mode,incoming):
    sites = np.repeat(data["sites"],len(u.PATTERNS),axis=0)
    L = rot.layout(data["table"])
    k = incoming[u.fork(len(data["sites"]))]
    signs = np.tile(data["patterns"][:,1],len(data["sites"]))
    # Both resolutions use the longer R-U7 schedule for every return visit.
    saved = u.slot(L,sites,signs,k,float(mode in ("live","fine")),4 if mode=="fine" else 2)
    end = saved["K"][-1]
    saved.update(measure(L,sites,end))
    if mode=="live":
        rev = end.reshape(-1,16,16).swapaxes(1,2).reshape(end.shape)
        mean = np.broadcast_to(end.mean(axis=1,keepdims=True),end.shape)
        for tag,replacement in [("average",(end+rev)/2),("mean",mean),("transpose",rev)]:
            values = {**u.probe(L,sites,replacement),**restore(L,sites[:,0],replacement)}
            saved.update({tag+"_"+key:v for key,v in values.items()})
    return saved

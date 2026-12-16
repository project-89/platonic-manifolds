"""R-H2. Write by phase kicks only. Read one impulse at the common operand."""
import numpy as np

from ..living.flow import capital
from ..living.study import R, evolve, put, require
from ..living.worlds import incidence

CASES = [(4, 95204), (8, 95208)]
GAPS = (.08, .68, .36, .20)
WASH = np.array([0., 2., 8., 32., 96.])
READ = np.array([0., .125, .5, 4.])
PRIMARY = 2  # wash index
EPS = np.array([0., .02, -.02, .01, -.01])
FLOOR = 1e-6


def streams(width, seed, pairs):
    """Matched pairs. Axis 0 is time. Adjacent trials have mirrored middles."""
    rng = np.random.default_rng(seed)
    # Site roles are public to the fixed observer. No label enters the ODE.
    ids = rng.permutation(1+2*width)
    rows = np.column_stack((np.repeat(ids[0], width), ids[1::2], ids[2::2]))
    a, b, end = rng.uniform([.25, .3, .12], [.55, .55, .25], (pairs, 3)).T
    # Balance cue direction and the order in which partners are serialized.
    cue, first = rng.permutation(np.tile([[1,1], [1,-1], [-1,1], [-1,-1]], (pairs//4, 1))).T
    kicks = np.zeros((5, pairs, 2, width))
    kicks[0, :, :, :2] = (cue*a)[:, None, None]
    kicks[1, :, :, :2] = (first*b)[:, None, None] * np.array([[1,-1], [-1,1]])
    kicks[2] = -kicks[1]
    kicks[3, :, :, :2] = end[:, None, None]
    kicks[4] = -kicks[3]
    return dict(rows=rows, pulses=kicks.reshape(5, 2*pairs, width))


def write(B, pulses, eta, refine):
    n = pulses.shape[1]
    x, k = np.zeros((n, B.shape[1])), np.ones((n, len(B)))
    before, jumps, legs = [], [], []
    for i, u in enumerate(pulses):
        before.append(x)
        x = x + u @ B
        jumps.append(capital(B, x, k, R) - capital(B, before[-1], k, R))
        t = [0., GAPS[i]] if i < len(GAPS) else WASH
        leg = evolve(B, x, k, t, eta=eta, refine=refine)
        x, k = leg["x"][-1], leg["k"][-1]
        legs.append(leg)
    out = dict(pre_x=np.array(before), jumps=np.array(jumps))
    for key in leg:
        out["event_"+key] = np.stack([v[key] for v in legs[:-1]])
        out["wash_"+key] = leg[key]
    return out


def partner(a):
    return a[np.arange(len(a)) ^ 1].copy()


def conditions(x, k, frozen):
    """Fork before reading. No input goes into the decoder except a response."""
    zero = np.zeros_like(x)
    moved = k.copy()
    moved[:, :4] = k[:, [2, 3, 0, 1]]
    uniform = np.broadcast_to(k.mean(axis=1, keepdims=True), k.shape)
    return {
        "reset": (zero, k, 1.), "natural": (x, k, 1.),
        "swap": (zero, partner(k), 1.), "restore": (zero, partner(partner(k)), 1.),
        "erase": (zero, uniform, 1.), "move": (zero, moved, 1.),
        "write_fixed": (zero, frozen, 1.), "read_fixed": (zero, k, 0.),
        "both_double": (zero, np.full_like(k, 2.), 0.),
        "residue": (x, uniform, 1.)
    }


def probes(B, hub, conditions, refine):
    """Batched quiet and signed probes. Preserve checkpoint data for all arms."""
    result = {}
    for eta in (1., 0.):
        selected = [a for a, (_, _, e) in conditions.items() if e == eta]
        if not selected:
            continue
        x, k = (np.vstack([conditions[a][i] for a in selected]) for i in (0, 1))
        x0 = np.tile(x, (len(EPS), 1))
        x0[:, hub] += np.repeat(EPS, len(x))
        # Resolve the fast shared phase before the slow tail.
        series = evolve(B, x0, np.tile(k, (len(EPS), 1)), READ[:-1], eta, 4*refine)
        tail = evolve(B, series["x"][-1], series["k"][-1], [0., READ[-1]-READ[-2]], eta, refine)
        for key, v in series.items():
            final = tail[key][-1:]
            if key in ("times","steps","tau"):
                final = final + v[-1]
            series[key] = np.concatenate((v, final))
        for key, v in series.items():
            if key in ("steps","times"):
                result[key] = v
            else:
                by_arm = v.reshape((len(READ), len(EPS), len(selected), -1) + v.shape[2:])
                for j, arm in enumerate(selected):
                    result[arm+"_"+key] = by_arm[:, :, j]
    return result


def simulate(width, seed, *, dev=False, refine=1):
    require((dev and seed not in {s for _,s in CASES}) or
            (not dev and (width,seed) in CASES), "history seed")
    world = streams(width, seed, 4 if dev else 32)
    B = incidence(1+2*width, world["rows"])
    result = dict(width=np.array(width), seed=np.array(seed), **world)
    for name, eta in [("live", 1.), ("frozen", 0.)]:
        put(result, name, write(B, world["pulses"], eta, refine))
    for w in range(len(WASH)):
        x, k = result["live_wash_x"][w], result["live_wash_k"][w]
        arms = conditions(x, k, result["frozen_wash_k"][w])
        if w != PRIMARY:
            arms = {arm: arms[arm] for arm in ("reset","natural")}
        put(result, f"w{w}", probes(B, world["rows"][0,0], arms, refine))
    return result


def derivative(y):
    coarse, fine = (y[:, 1]-y[:, 2])/.04, (y[:, 3]-y[:, 4])/.02
    return (4*fine-coarse)/3


def gap(y, rows):
    """Higher output response at B means that A transmitted less."""
    return y[..., rows[1, 2]] - y[..., rows[0, 2]]


def analytic(B, hub, k):
    """Fixed-bond exact infinitesimal read, independent of the numerical solver."""
    values, U = np.linalg.eigh((B.T*k[:, None, :]) @ B)
    return (U @ (np.exp(-READ[:, None, None]*values)*U[:, hub, :])[..., None])[..., 0]


def maxabs(v):
    return float(np.max(np.abs(v)))


def score(margin, answer):
    signed = margin*answer
    good = signed > FLOOR
    ties = np.abs(signed) <= FLOOR
    return dict(correct=int(good.sum()), tied=int(ties.sum()),
                pairs=int(good.reshape(-1, 2).all(axis=1).sum()),
                min_signed=float(signed.min()), median_signed=float(np.median(signed)),
                max_abs=maxabs(margin))


def simple_trace(u):
    """Two ordinary decaying scalars per row, with the same signed event inputs."""
    activity, energy = np.zeros_like(u[0]), np.zeros_like(u[0])
    for pulse, dt in zip(u, [0., *GAPS]):
        activity = activity*np.exp(-dt) + pulse
        energy = energy*np.exp(-dt) + activity**2
    return activity[:,0]-activity[:,1], energy[:,0]-energy[:,1]


def summarize(raw):
    rows, u = raw["rows"], raw["pulses"]
    n = len(rows)
    B = incidence(1+2*n, rows)
    # Future rule: revisit the leg whose first split kick agreed with the opening cue.
    truth = np.sign(u[0,:,0]*u[1,:,0])
    N = len(truth)
    require(np.array_equal(partner(truth), -truth), "imbalanced partners")
    for key, v in streams(n, int(raw["seed"]), N//2).items():
        require(np.array_equal(raw[key], v), "stream mismatch")
    require(np.array_equal(partner(u.swapaxes(0,1)), u[[0,2,1,3,4]].swapaxes(0,1)), "order")
    require(np.array_equal(raw["live_wash_times"], WASH), "wash checkpoints")
    out = dict(legs=n, pairs=N//2, seed=int(raw["seed"]), washes=[])
    checks = {}
    for mode in ("live", "frozen"):
        jumps = raw[mode+"_jumps"]
        checks[mode+"_pair_work_gap"] = maxabs(jumps-partner(jumps.T).T)
        for part in ("event","wash"):
            f = raw[mode+"_"+part+"_F"]
            require(np.min(np.diff(f, axis=1 if part == "event" else 0)) >= -1e-9, "write loss")
    out["max_write_jump"] = maxabs(raw["live_jumps"])
    out["min_write_k"] = float(raw["live_event_k"].min())
    for w, wash in enumerate(WASH):
        pre = f"w{w}_"
        require(np.array_equal(raw[pre+"times"], READ), "read checkpoints")
        x, k = raw["live_wash_x"][w], raw["live_wash_k"][w]
        def field(name, key):
            return raw[pre+name+"_"+key]
        row = dict(wait=float(wash), max_phase=maxabs(x), max_pair_phase=maxabs(x-partner(x)),
                   max_pair_k=maxabs(k-partner(k)), mean_k=float(k.mean()),
                   max_pair_total=maxabs((k-partner(k)).sum(axis=1)),
                   reset_jump_max=maxabs(capital(B, np.zeros_like(x), k, R)-capital(B,x,k,R)),
                   read={})
        margins = {}
        for arm, (xx, kk, _) in conditions(x,k,raw["frozen_wash_k"][w]).items():
            if w != PRIMARY and arm not in ("natural","reset"):
                continue
            y, strengths, f = (field(arm, key) for key in ("x","k","F"))
            require(np.array_equal(y[0,0], xx) and np.array_equal(strengths[0,0], kk), "fork")
            require(np.min(np.diff(f, axis=0)) >= -1e-9, "read loss")
            m = margins[arm] = gap(derivative(y), rows)
            row["read"][arm] = [score(v,truth) for v in m]
        out["washes"].append(row)
        if w != PRIMARY:
            continue
        checks.update(swap=maxabs(margins["swap"]-partner(margins["reset"].T).T),
                      restore=maxabs(margins["restore"]-margins["reset"]),
                      analytic=maxabs(analytic(B,rows[0,0],k)-derivative(field("read_fixed","x"))),
                      equal_pull=maxabs(field("reset","tau")[:,0] -
                                        partner(field("reset","tau")[:,0].T).T))
        s = margins["reset"][1]
        # Scores using direct access to the table or external history, kept separate.
        independent = np.repeat(np.tile([1.,-1.], N//4), 2)
        directed, energy = simple_trace(u)
        out["controls"] = dict(swap_donor=score(margins["swap"][1], -truth),
            zero_activity=score(gap(field("reset","x")[1,0],rows), truth),
            natural_quiet=score(gap(field("natural","x")[1,0],rows), truth),
            independent_target=score(s, independent),
            direct_strength=score(k[:,1]-k[:,0], truth),
            fixed_prediction=score(gap(analytic(B,rows[0,0],k)[1], rows), truth),
            counts=score((u[:,:,0]!=0).sum(axis=0)-(u[:,:,1]!=0).sum(axis=0),truth),
            last=score(u[-1,:,0]-u[-1,:,1], truth),
            signed_recency=score(directed,truth), decayed_squares=score(energy,truth),
            event_rule=score(u[0,:,0]*u[1,:,0], truth))
    out["checks"] = checks
    require(all(np.min(arr) > 0 for key,arr in raw.items() if key.endswith("_k")), "strength")
    require(max(checks.values()) < 1e-6 and max(r["max_pair_total"] for r in out["washes"]) < 1e-9,
            "unmatched control or numerical error")
    arm = out["washes"][PRIMARY]["read"]
    good = arm["reset"][1]["pairs"] >= .9*N/2
    blank = all(arm[a][1]["tied"] == N for a in ("move","erase","write_fixed","both_double"))
    follows = out["controls"]["swap_donor"]["pairs"] == arm["reset"][1]["pairs"]
    out["decisions"] = dict(recall=good, localization=bool(good and blank and follows),
        natural=bool(good and out["washes"][PRIMARY]["max_pair_phase"] < 1e-8 and
                     arm["natural"][1]["pairs"] >= .9*N/2 and arm["residue"][1]["tied"] == N))
    return out

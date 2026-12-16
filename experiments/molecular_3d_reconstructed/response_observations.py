"""M3D-11. Reconstruct the instrument, visible inputs and withheld response separately."""

import numpy as np

from .adapter import require
from .response_force import DEV, PAIRS, axial, frame
from .response_score import score

ROT = np.array([[-1., 2., 2.], [2., -1., 2.], [2., 2., -1.]])/3
SHIFT = np.array([.75, -.5, 1.25])


def check_force(obs, audit):
    f, xyz = np.array(obs["force"]), np.array(obs["xyz"])
    net = float(np.linalg.norm(f.sum(0)))
    torque = float(np.linalg.norm(np.cross(xyz, f).sum(0)))
    require(net < 1e-6 and torque < 1e-6, "Force or torque residual")
    audit["net"].append(net)
    audit["torque"].append(torque)


def audit_log():
    return {key: [] for key in ("net", "torque", "force_energy", "curvature_energy",
                                "halving", "cold_center", "cold_curvature")}


def slope(center, steps, audit):
    values = []
    for row in steps:
        u, h = np.array(row["u"]), row["h"]
        minus, plus = row["points"]
        for obs in (minus, plus):
            check_force(obs, audit)
        force = float(np.sum(u*center["force"]))
        g = (minus["E"]-plus["E"])/(2*h)
        k = float(np.sum(u*np.subtract(minus["force"], plus["force"]))/(2*h))
        e = (minus["E"]+plus["E"]-2*center["E"])/(h*h)
        audit["force_energy"].append(abs(force-g))
        audit["curvature_energy"].append(abs(k-e))
        require(abs(force-g) < 5e-5 and abs(k-e) < 1e-4, "Energy/force mismatch")
        values.append(k)
    if len(values) == 2:
        gap = abs(values[0]-values[1])
        require(gap < 1e-4, "Probe resolution failure")
        audit["halving"].append(gap)
    return values[-1]


def stress(center):
    xyz, f = np.array(center["xyz"]), np.array(center["force"])
    return float(sum(f[i] @ (xyz[1]-xyz[i]) / np.sum((xyz[1]-xyz[i])**2) for i in (0, 2)))


def visible(row, audit):
    case, center, pairs = row["case"], row["center"], row["pairs"]
    check_force(center, audit)
    z, xyz, masses = case["Z"], np.array(center["xyz"]), np.array(row["masses"])
    fields = []
    for (i, j), meta, probe in zip(PAIRS, pairs, row["axial"], strict=True):
        u = axial(xyz, masses, i, j)
        require(all(np.array_equal(u, step["u"]) for step in probe), "Probe mismatch")
        fields.append([np.linalg.norm(xyz[i]-xyz[j]), z[i]+z[j], meta["c_AB"], meta["BW"],
                       np.sum(u*center["force"]), meta["s1"], slope(center, probe, audit)])
    ordered = np.sort(np.asarray(fields).T, axis=1)
    require(ordered.shape == (7, 3) and np.isfinite(ordered).all(), "Invalid measurements")
    return dict(id=case["id"], group=case["group"], base=ordered[:5].ravel().tolist(),
                static=ordered[5].tolist(), stretch=ordered[6].tolist())


def withheld(row, audit):
    center = row["center"]
    check_force(center, audit)
    k = slope(center, row["side"], audit)
    if "cold" not in row:
        return k, None
    minus, mid, plus = row["cold"]["points"]
    cold = (minus["E"]+plus["E"]-2*mid["E"])/row["cold"]["h"]**2
    dev = abs(mid["E"]-center["E"])
    require(dev < 1e-7 and abs(k-cold) < 1e-4, "Cold energy cross-check failed")
    audit["cold_center"].append(dev)
    audit["cold_curvature"].append(abs(k-cold))
    return k, cold


def calibration(instrument):
    first = frame("calibration", DEV)
    other = dict(first, id="calibration-transformed",
                 xyz=(np.array(first["xyz"])[::-1] @ ROT + SHIFT).tolist())
    return [dict(inputs=instrument.stretch(c), target=instrument.bend(c, axis))
            for c, axis in ((first, (0., 1., 0.)), (other, ROT[1]))]


def forces(check):
    yield check["inputs"]["center"]
    for pair in check["inputs"]["axial"]:
        for step in pair:
            yield from step["points"]
    yield check["target"]["center"]
    for step in check["target"]["side"]:
        yield from step["points"]


def validate(rows):
    audit = audit_log()
    records = []
    for row in rows:
        data = visible(row["inputs"], audit)
        records.append(data["base"]+data["static"]+data["stretch"]+list(withheld(row["target"], audit)))
    first, other = rows
    # Reversing terminal order sends pairs (01,02,12) to (12,02,01).
    swap = dict(other, inputs=dict(other["inputs"], axial=other["inputs"]["axial"][::-1]))
    err = [float(np.max(abs(np.subtract(*records))))]
    for a, b in zip(forces(first), forces(swap), strict=True):
        err.extend([abs(a["E"]-b["E"]),
                    float(np.max(abs(np.array(a["force"])[::-1] @ ROT - b["force"])))])
    require(max(err) < 1e-6, "Failed rotation, translation or reversal")
    return dict(symmetry=max(err), maxima={k: max(v) for k, v in audit.items()})


def features(inputs):
    audit = audit_log()
    return [visible(row, audit) for row in inputs]


def evaluate(inputs, folds, targets):
    audit, force, energy = audit_log(), {}, {}
    for source, target in zip(inputs, targets, strict=True):
        require(source["case"] == target["case"] and source["center"] == target["center"],
                "Different center state between input and target")
        visible(source, audit)
        k, cold = withheld(target, audit)
        case = source["case"]
        key = case["id"]
        force[key] = dict(group=case["group"], stress=stress(source["center"]), k=k)
        energy[key] = dict(force[key], k=cold)
    return dict(force=score(folds, force), energy=score(folds, energy),
                maxima={k: max(v) for k, v in audit.items()})


def sensitivity(targets, larger):
    audit, results = audit_log(), {}
    nominal = [t for t in targets if t["case"]["id"].endswith("-100")]
    for a, b in zip(nominal, larger, strict=True):
        require(a["case"] == b["case"], "Basis comparison drift")
        primary, alt = withheld(a, audit)[0], withheld(b, audit)[0]
        results[a["case"]["id"]] = dict(primary=primary, larger=alt, change=alt-primary,
                                         sign_flip=bool(np.sign(primary) != np.sign(alt)))
    return results

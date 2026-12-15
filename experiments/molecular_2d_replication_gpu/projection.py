"""Standalone I5 projections. Only the 768 reference rows define the rotations."""
import numpy as np

if __package__:
    from experiments.molecular_2d_intervention.maps import _chart
    from experiments.molecular_2d_matrix.views import rotate, unit
else:
    from numerics import _chart, rotate, unit


def project(data, ref, states):
    target = ref.reshape(len(ref),-1)
    y, mu, basis = _chart(target)
    radius = np.linalg.norm(target-mu, axis=1).mean()
    shape = (len(states)//3, 3, *states.shape[1:])
    out = {}

    def decode(pred):
        return (mu+radius*(pred@basis.T)).reshape(shape).astype(np.float32)

    for key in ("live","fixed","fp","zeronn","spelling",*(f"gaussian{i}" for i in range(8))):
        x, q = data[key+"_x"], data[key+"_q"]
        rotation = rotate(x,y)[0]
        out[key] = decode(q@rotation)
        if key in ("live","zeronn"):
            for i,order in enumerate(data["shuffles"]):
                out[f"{key}_shuffle{i}"] = decode(q@rotate(x,y[order])[0])
            out[key+"_donor"] = out[key].reshape(states.shape)[data["donor"]]
        if key=="zeronn":
            out["name"] = decode(data["name_q"]@rotation)
    out["native"] = states.reshape(shape)
    out["shared"] = np.repeat(out["native"].mean(1,keepdims=True),3,axis=1)
    return out,mu


def geometry(patches, mu):
    def normalized(values):
        x = values.reshape(len(values),3,-1).astype(float)
        norms = np.linalg.norm(x,axis=-1,keepdims=True)
        if not np.all(norms>0):
            raise ValueError("Degenerate direction")
        return x/norms

    def centered(values):
        return normalized(values.reshape(len(values),3,-1)-mu)

    native = patches["native"]
    targets = centered(native).swapaxes(-1,-2)
    residual = normalized(native.astype(float)-patches["spelling"]).swapaxes(-1,-2)
    scores, adjusted = [], []
    for block in patches.values():
        pred = centered(block)
        scores.append(pred@targets)
        adjusted.append(pred@residual)
    return dict(scores=np.stack(scores),residual=np.stack(adjusted))

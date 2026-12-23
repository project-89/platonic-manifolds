"""Descriptive separation of magnitude, shape and material response. No selection."""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_locality"


def side(y):
    # device, material, side, gap, sign, time
    h = (y[...,0,:]-y[...,1,:])/.16
    return h[:,:,0]-h[:,:,1]


def size(v):
    return np.sqrt(np.mean(v**2,axis=-1))


def profile(a,b):
    # Compare predicted a to true b per device. A zero forecast has undefined
    # direction but contributes zero shape loss in the exact decomposition.
    a,b = [x.reshape(len(x),-1) for x in (a,b)]
    p,q = size(a),size(b)
    if np.any(q==0.):
        raise ValueError("No reference response")
    dot = np.mean(a*b,axis=-1)
    den = q*q+.001**2
    magnitude = (p-q)**2/den
    shape = 2*(p*q-dot)/den
    full = size(a-b)**2/den
    np.testing.assert_allclose(full,magnitude+shape,rtol=2e-12,atol=1e-12)
    nonzero = p>0.
    return dict(reference_rms=float(np.median(q)), predicted_rms=float(np.median(p)),
                relative_size=float(np.median(p/q)), projection=float(np.median(dot/(q*q))),
                direction_defined=int(nonzero.sum()),
                cosine=float(np.median(dot[nonzero]/(p*q)[nonzero])) if nonzero.any() else None,
                magnitude_loss=float(magnitude.mean()),shape_loss=float(shape.mean()),loss=float(full.mean()))


def document():
    with np.load(OUT/"base_targets.npz") as f:
        source = side(f["free"])
        reset = side(f["rest"])
        flat = side(f["uniform_rest"])
    with np.load(OUT/"transplants.npz") as f:
        swap = {k:np.median(f[k],axis=0).tolist() for k in
                ("relative_size","true_size","written_size","cosine","forced_cosine")}
        transplant = {k:profile(side(f[k][:,None])[:,0],reset[:,0])
                      for k in ("live_rest","true_to_live","written_to_device")}
    # Conditioning noise is paired across material twins. These differences
    # describe the generator. No predictor has paired access at test time.
    with np.load(OUT/"base_input.npz") as f:
        obs = f["observed"].reshape(120,len(source),3,2,4)
        drive = f["torque"].reshape(120,len(source),3,2,8)
    shifts = {}
    for j,key in [(1,"shared"),(2,"instant")]:
        np.testing.assert_array_equal(drive[:,:,0],drive[:,:,j])
        diff = obs[:,:,0,0]-obs[:,:,j,0]
        shifts[key] = float(np.median(np.sqrt(np.mean(diff*diff,axis=(0,2)))/.015))
    y = source[:,0]
    average = json.loads((OUT/"summary.json").read_bytes())["final"]["means"]
    models = {}
    for name in sorted(average):
        with np.load(OUT/f"base_forecast_{name}.npz") as f:
            z = side(f["y"])
        p = dict(local=profile(z[:,0],y),gaps=[profile(a,b) for a,b in zip(
                 z[:,0].transpose(1,0,2),y.transpose(1,0,2),strict=True)])
        np.testing.assert_allclose(p["local"]["loss"],average[name]["side"],rtol=2e-12)
        for j,key in [(1,"shared"),(2,"instant")]:
            diff = profile(z[:,0]-z[:,j],y-source[:,j])
            np.testing.assert_allclose(diff["loss"],average[name]["difference_"+key],rtol=2e-12)
            p[key] = dict(change=diff,median_gap_amplitudes=np.median(size(z[:,j]),axis=0).tolist())
        models[name] = p
    return dict(tier="PRELIMINARY / EXPLORATORY",n=len(y),
                max_control_after_reset=float(abs(reset[:,1:]).max()),
                max_after_flattening=float(abs(flat).max()),source_vs_reset=profile(y,reset[:,0]),
                paired_visible_change_in_noise_units=shifts,bonds=swap,stopped=transplant,models=models)


if __name__ == "__main__":
    json.dump(document(),sys.stdout,sort_keys=True,indent=2,allow_nan=False)
    print()

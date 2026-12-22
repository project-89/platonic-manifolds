"""The measured device. No phase, CLR, or forecast code is used here."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

N = 8
DT = 0.1
PULSE, QUIET = 120, 60
VISIBLE = (0, 2, 4, 6)
NOISE = 0.015
DEV = tuple(range(512000, 512048))
TEST = tuple(range(513000, 513128))
DEV_SITE, TEST_SITE = 1, 7


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()


@dataclass(frozen=True)
class Evidence:
    """Public to the predictors. Shapes are (ticks, histories, channels)."""
    torque: np.ndarray
    observed: np.ndarray


@dataclass(frozen=True)
class Device:
    """Private to the simulator and scorer. Never supplied to prediction."""
    k: np.ndarray
    alpha: np.ndarray
    drag: np.ndarray
    release: np.ndarray
    rows: list


def stimulus(seed):
    rng = np.random.default_rng(seed)
    k = rng.uniform(.9, 1.1, N)
    alpha = rng.uniform(.7, 1.1)
    drag = rng.uniform(.12, .18)
    site = int(rng.choice(VISIBLE))
    side = int(rng.choice([-1, 1]))
    amplitude = float(rng.choice([.18, .48]))
    omega = rng.uniform([.68, 1.24], [.88, 1.62])
    phase = rng.uniform(0, 2*np.pi, 2)
    t = (np.arange(PULSE)[:, None] + .5) * DT
    pulse = amplitude * np.sin(np.pi*t/(PULSE*DT))**2 * np.sin(t*omega + phase)
    u = np.zeros((PULSE, N))
    u[:, site] = pulse[:, 0]
    u[:, (site+4) % N] = .80 * pulse[:, 1]
    u[:, (site+2*side) % N] = -u.sum(axis=1)
    noise = rng.normal(0., NOISE, (PULSE, len(VISIBLE)))
    row = dict(seed=seed, site=site, side=side, amplitude=amplitude, omega=omega.tolist(),
               phase=phase.tolist(), k=k.tolist(), alpha=alpha, drag=drag,
               pulse_sha256=digest(u), device_sha256=digest([*k, alpha, drag]))
    return u, noise, row


def force(x, k, alpha):
    # Nonperiodic displacements. The tangent stiffness decreases with strain.
    extension = np.roll(x, -1, axis=1) - x
    tension = k * extension / np.sqrt(1 + alpha*extension**2)
    return tension - np.roll(tension, 1, axis=1)


def simulate(k, alpha, drag, state, torques, steps):
    """Strang split with exact damping and velocity Verlet. Piecewise constant drive."""
    h = DT / steps
    x, v = state.copy()
    damping = np.exp(-drag*h/2)
    out = []
    f = force(x, k, alpha)
    for u in torques:
        for _ in range(steps):
            v = damping*v + (h/2)*(f+u)
            x = x + h*v
            f = force(x, k, alpha)
            v = damping*(v + (h/2)*(f+u))
        out.append(x)
    return np.stack(out), np.stack([x, v])


def listen(seeds, steps=16):
    torque, noise, rows = zip(*(stimulus(s) for s in seeds))
    u = np.stack(torque, axis=1)
    k = np.array([row["k"] for row in rows])
    alpha = np.array([row["alpha"] for row in rows])[:, None]
    drag = np.array([row["drag"] for row in rows])[:, None]
    xs, end = simulate(k, alpha, drag, np.zeros((2, len(rows), N)), u, steps)
    y = xs[:, :, VISIBLE] + np.stack(noise, axis=1)
    for j, row in enumerate(rows):
        row["observed_sha256"] = digest(y[:, j])
        row["peak_strain"] = float(np.max(np.abs(np.diff(xs[:, j], axis=-1,
                                                        append=xs[:, j, :1]))))
    u.setflags(write=False)
    y.setflags(write=False)
    return Evidence(u, y), Device(k, alpha, drag, end, list(rows))


def decay(device, target, steps=16):
    if target in VISIBLE:
        raise ValueError("Target was observed")
    xs, _ = simulate(device.k, device.alpha, device.drag, device.release,
                     np.zeros((QUIET, 1, N)), steps)
    return xs[:, :, target].T.copy()

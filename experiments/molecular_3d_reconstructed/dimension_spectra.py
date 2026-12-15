"""M3D-07. Label-free spectral diagnostics on a completed reference solve."""

import numpy as np

from .adapter import require


def _modes(z):
    """Use the unscaled scatter matrix. No variation means zero occupied modes."""
    scatter = z.T @ z
    trace = float(np.trace(scatter))
    spectrum = np.linalg.eigvalsh(scatter)[::-1]
    if trace == 0:
        return spectrum.tolist(), 0., 0
    pr = trace ** 2 / float(np.square(scatter).sum())
    d95 = 1 + int(np.searchsorted(np.cumsum(spectrum), .95 * trace))
    return spectrum.tolist(), pr, d95


def geometry(kernel, anchors):
    """Score unit reference rows at both exponents, without changing the bath.

    Anchor widths use 95% of trace. Kernel retention instead measures squared
    positive spectral mass, the reference for the trace-only p=1/2 relaxation.
    """
    k, z = (np.asarray(x, dtype=float) for x in (kernel, anchors))
    require(z.ndim == 2 and z.size and k.shape == (len(z), len(z))
            and np.isfinite(k).all() and np.isfinite(z).all()
            and np.allclose(k, k.T, atol=1e-12, rtol=0)
            and np.allclose(np.square(z).sum(axis=1), 1., atol=1e-10, rtol=0),
            "Expected symmetric kernel and finite unit anchors")
    spectrum, pr, d95 = _modes(z)
    # Shift first so identical rows center to exactly zero even after summation.
    shifted = z - z[0]
    centered, centered_pr, centered_d95 = _modes(shifted - shifted.mean(axis=0))
    total = float(np.square(z).sum())
    alignment = float(np.sum(z * (k @ z)))
    capital_half = alignment * pr ** .5

    eigenvalues = np.linalg.eigvalsh(k)[::-1]
    positive = np.maximum(eigenvalues, 0.)
    mass = np.square(positive)
    norm_sq = float(mass.sum())
    require(norm_sq > 0., "Kernel has no positive spectral mass")
    return dict(pr=pr, centered_pr=centered_pr, d95=d95, centered_d95=centered_d95,
                mean_share=float(np.square(z.mean(axis=0)).sum() * len(z) / total),
                leading_share=spectrum[0] / total, alignment=alignment,
                capital_half=capital_half, capital_one=alignment * pr,
                efficiency_half=capital_half / (len(z) * norm_sq ** .5),
                relaxed_pr=float(positive.sum() ** 2 / norm_sq),
                retained16=float(mass[:16].sum() / norm_sq),
                retained32=float(mass[:32].sum() / norm_sq),
                spectrum=spectrum, centered_spectrum=centered,
                kernel_spectrum=eigenvalues.tolist())

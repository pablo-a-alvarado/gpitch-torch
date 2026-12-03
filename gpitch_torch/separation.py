"""Window-by-window source separation, the core loop of GPitch's ``SoSp`` class
without its dataset paths: fit an SGPRSS model on each overlapping window of
the mixture and stitch the per-source estimates back together."""
import copy

import numpy as np

from .sgpr_ss import SGPRSS
from .utils import init_liv, windowed, merged_mean


def separate(x, y, kernels, window_size=2001, maxiter=500, lr=0.01, noise_var=1.0,
             reset_kernels=True, verbose=False, **liv_kwargs):
    """Separate a mixture into one source per kernel.

    Args:
        x, y: time (N, 1) and mixture (N, 1).
        kernels: one kernel per source (e.g. ``MaternSpectralMixtureKernel``
            initialised from isolated notes).
        window_size: odd window length, in samples; windows overlap by 50%.
        reset_kernels: start every window from the initial kernels (GPitch's
            ``reset_model``); otherwise carry learned values over.
    Returns:
        sources: list of (n, 1) arrays (n covers the windows used), and the
        (num_sources, num_windows) matrix of learned kernel variances.
    """
    xs, ys = windowed(x, y, window_size)
    init = copy.deepcopy(kernels)
    means = [[] for _ in kernels]
    variances = np.zeros((len(kernels), len(xs)))
    current = kernels
    for w, (xw, yw) in enumerate(zip(xs, ys)):
        z = init_liv(xw, yw, **liv_kwargs)[0][1][0]
        if z.shape[0] == 0:  # silent window
            for i in range(len(kernels)):
                means[i].append(np.zeros_like(yw))
            continue
        if reset_kernels:
            current = copy.deepcopy(init)
        model = SGPRSS(xw, yw, z, current, noise_var=noise_var)
        model.fit(maxiter=maxiter, lr=lr, verbose=0)
        m, _ = model.predict_sources(xw)
        for i in range(len(kernels)):
            means[i].append(m[i])
            if hasattr(model.kernels[i], "variance"):
                variances[i, w] = model.kernels[i].variance.item()
        if verbose:
            print(f"window {w + 1}/{len(xs)}  noise {model.noise_var.item():.2e}")
        current = list(model.kernels)
    sources = [merged_mean(mi, window_size) for mi in means]
    return sources, variances

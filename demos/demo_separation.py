"""Source separation demo on a synthetic C-major chord.

Three notes (C4, E4, G4), each with 4 decaying harmonics and its own onset,
are mixed. Each note gets a Matern-1/2 spectral mixture kernel built from
its known harmonics, and SGPRSS recovers the three sources window by window.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gpitch_torch as gpt

rng = np.random.default_rng(1)
fs = 16000
n = 8001  # 0.5 s
x = np.arange(n).reshape(-1, 1) / fs
f0s = gpt.utils.midi2freq([60, 64, 67])
energies = np.array([1.0, 0.5, 0.25, 0.125])
onsets = [0.0, 0.1, 0.2]

sources = []
for f0, t0 in zip(f0s, onsets):
    s = sum(e * np.sin(2 * np.pi * (h + 1) * f0 * x) for h, e in enumerate(energies))
    env = np.where(x >= t0, np.exp(-4.0 * (x - t0)), 0.0)
    sources.append(0.3 * s * env)
y = sum(sources) + 1e-3 * rng.standard_normal((n, 1))

kernels = [gpt.MaternSpectralMixtureKernel(frequency=f0 * np.arange(1, 5), energy=energies / energies.sum(),
                                           lengthscale=0.05, variance=0.1, learn_lengthscale=False)
           for f0 in f0s]

est, var_matrix = gpt.separate(x, y, kernels, window_size=801, maxiter=200, lr=0.05, noise_var=1e-3, verbose=True)

m = est[0].shape[0]
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for i, name in enumerate(["C4", "E4", "G4"]):
    err = est[i] - sources[i][:m]
    snr = 10 * np.log10(np.sum(sources[i][:m] ** 2) / np.sum(err ** 2))
    print(f"{name}: SNR of the separated source {snr:.1f} dB")
    axes[i].plot(x[:m], sources[i][:m], "k", lw=1, label=f"true {name}")
    axes[i].plot(x[:m], est[i], "C1--", lw=1, label="estimate")
    axes[i].legend(loc=1)
axes[-1].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig("demo-separation.png", dpi=120)

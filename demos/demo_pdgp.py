"""Modulated GP demo (port of GPitch's demos/scripts/demo-modgp.py).

A synthetic note, a sum of three harmonics (15, 30, 45 Hz) times a two-bump
envelope, is decomposed into an activation (envelope) and a quasi-periodic
component with the Pdgp model.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import gpytorch

import gpitch_torch as gpt


def per_fun(xin, npartials, freq):
    f = np.zeros(xin.shape)
    for i in range(npartials):
        f += np.sin(2 * np.pi * xin * (i + 1) * freq)
    return f / np.max(np.abs(f))


def plot_predict(ax, x, mean, var, z=None, label="prediction"):
    ax.plot(x, mean, lw=2, label=label)
    ax.fill_between(x.ravel(), (mean - 2 * np.sqrt(var)).ravel(), (mean + 2 * np.sqrt(var)).ravel(), alpha=0.2)
    if z is not None:
        ax.plot(z, -np.ones_like(z) * np.abs(mean).max() * 1.1, "k|", mew=1, label="inducing points")


rng = np.random.default_rng(0)
n, fs = 16000, 16000
x = np.linspace(0., (n - 1.) / fs, n).reshape(-1, 1)
component = per_fun(x, npartials=3, freq=15.)
envelope = np.exp(-25 * (x - 0.33) ** 2) + np.exp(-75 * (x - 0.66) ** 2)
envelope /= np.max(np.abs(envelope))
noise_var = 1e-6
y = component * envelope + np.sqrt(noise_var) * rng.standard_normal((n, 1))

# inducing points at the extrema of the data
(z_act, z_com), u = gpt.utils.init_liv(x=x, y=y, win_size=31, thres=0.05, dec=1)

# kernels: Matern-3/2 for the activation, Matern-1/2 spectral mixture for the component
kact = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5))
kact.base_kernel.lengthscale = 1.0
kact.outputscale = 1.0
kcom = gpt.MaternSpectralMixtureKernel(frequency=[15., 30., 45.], energy=[1., 1., 1.], lengthscale=1.0)

model = gpt.Pdgp(x, y, z_act, z_com, [kact], [kcom])
model.fit(maxiter=1000, lr=0.005, minibatch_size=100, verbose=100)

xtest = x[::4]
mu_a, var_a, mu_c, var_c, src = model.predict(xtest)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
axes[0].plot(x, y, "k--", label="data")
axes[0].plot(xtest, src[:, 0], lw=2, label="prediction")
axes[0].plot(z_com[0], u, "o", mfc="none", ms=7, mew=2, label="maxima data (ind. points)")
axes[0].legend(loc=1)
axes[1].plot(x, envelope, "k--", label="envelope")
axes[1].plot(xtest, gpt.utils.logistic(mu_a[:, 0]), lw=2, label="logistic(activation)")
axes[1].legend(loc=1)
plot_predict(axes[2], xtest, mu_c[:, 0], var_c[:, 0])
axes[2].plot(x, component, "k--", lw=1, label="component")
axes[2].legend(loc=1)
axes[2].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig("demo-pdgp.png", dpi=120)
rmse = np.sqrt(np.mean((src[:, 0:1] - (component * envelope)[::4]) ** 2))
print(f"RMSE of the reconstructed signal: {rmse:.4f}")

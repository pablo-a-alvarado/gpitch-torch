# GPitch-Torch

Gaussian process models for **multi-pitch detection** and **source separation** in music signals, built on [PyTorch](https://pytorch.org) and [GPyTorch](https://gpytorch.ai).

This is a port of [GPitch](https://github.com/pablo-a-alvarado/gpitch), which I originally wrote with GPflow 0.x and TensorFlow 1 during my PhD at Queen Mary University of London. The models are the ones described in:

* P. A. Alvarado, M. A. Álvarez, D. Stowell. *Sparse Gaussian process audio source separation using spectrum priors in the time-domain.* ICASSP 2019. [arXiv:1810.12679](https://arxiv.org/abs/1810.12679)
* P. A. Alvarado, D. Stowell. *Efficient learning of harmonic priors for pitch detection in polyphonic music.* [arXiv:1705.07104](https://arxiv.org/abs/1705.07104)

## What is in the package

| GPitch (GPflow/TF1) | GPitch-Torch | What it does |
|---|---|---|
| `MercerMatern12sm` | `MaternSpectralMixtureKernel` | Matern-1/2 envelope × sum of cosines, one per partial of a note |
| `MpdLik` | `expected_log_lik` | Likelihood for y = Σ σ(g_k) f_k + noise, with Gauss-Hermite expectations |
| `pdgp.Pdgp` | `Pdgp` | Pitch detection GP: one activation and one component SVGP per pitch |
| `sgpr_ss.SGPRSS` | `SGPRSS` | Sparse GP regression with one kernel per source, and the posterior of each source |
| `separation.SoSp` (loop) | `separate` | Window-by-window separation with 50% overlap-add |
| `init_liv`, `init_cparam`, windowing | `utils` | Inducing points at signal extrema, partials from the spectrum, windowing |

Changes from the original:

* Python 3, PyTorch ≥ 2 and GPyTorch ≥ 1.11; double precision by default.
* Optimisation with Adam (or L-BFGS for `SGPRSS`) instead of TF1 optimisers.
* `SGPRSS.predict_sources` uses each source's own kernel diagonal for the variance (the original used the full sum).
* `init_cparam` uses `scipy.signal.find_peaks` instead of `peakutils`.
* Dataset paths from the C4DM server are gone; `separate` takes arrays.

## Install

```bash
git clone https://github.com/pablo-a-alvarado/gpitch-torch.git
cd gpitch-torch
pip install -e .
```

## Quick start

```python
import numpy as np
import gpytorch
import gpitch_torch as gpt

fs = 16000
x = np.arange(fs).reshape(-1, 1) / fs
y = ...  # one note, shape (N, 1)

(z_act, z_com), _ = gpt.utils.init_liv(x, y, win_size=31, thres=0.05)
kact = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5))
kcom = gpt.MaternSpectralMixtureKernel(frequency=[15., 30., 45.], energy=[1., 1., 1.])

model = gpt.Pdgp(x, y, z_act, z_com, [kact], [kcom])
model.fit(maxiter=1000, lr=0.005, minibatch_size=100)
mean_act, var_act, mean_com, var_com, source = model.predict(x)
```

## Tutorial

[`tutorials/01_introduction.ipynb`](tutorials/01_introduction.ipynb) is a short introduction that runs on a CPU in under a minute: the note kernel and its parameters, learning the partials of a note from a recording, pitch detection with `Pdgp`, and source separation with `SGPRSS`.

```bash
pip install jupyter
jupyter notebook tutorials/01_introduction.ipynb
```

## Demos

```bash
cd demos
python demo_pdgp.py         # envelope × component decomposition of a synthetic note
python demo_separation.py   # separation of a synthetic C-major chord into C4, E4, G4
```

![PDGP demo](demos/demo-pdgp.png)

![Separation demo](demos/demo-separation.png)

## Tests

```bash
pytest tests
```

The tests check that the kernel equals GPitch's Mercer form, that the expected log-likelihood matches Monte Carlo, that the SGPR bound equals the exact marginal likelihood when Z = X, and that the sources add up to the mixture.

## License

Apache 2.0, as the original GPitch.

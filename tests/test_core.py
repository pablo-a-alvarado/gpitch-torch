import math

import numpy as np
import torch

import gpitch_torch as gpt


def test_kernel_matches_mercer_form():
    """The stationary form equals GPitch's Mercer (cos/sin feature) form."""
    k = gpt.MaternSpectralMixtureKernel(frequency=[3., 7.], energy=[0.6, 0.4], lengthscale=0.5, variance=2.)
    x = torch.linspace(0, 1, 25).reshape(-1, 1)
    K = k(x).to_dense()
    f = torch.tensor([3., 7.]); e = torch.tensor([0.6, 0.4])
    phi = torch.cat([e.sqrt() * torch.cos(2 * math.pi * f * x), e.sqrt() * torch.sin(2 * math.pi * f * x)], 1)
    r = (x - x.T).abs()
    K_mercer = 2. * torch.exp(-r / 0.5) * (phi @ phi.T)
    assert torch.allclose(K, K_mercer, atol=1e-10)
    assert torch.allclose(k(x, diag=True), torch.diagonal(K))


def test_expected_log_lik_monte_carlo():
    torch.manual_seed(0)
    n, k = 4, 2
    y = torch.randn(n)
    mg, vg = torch.randn(n, k), torch.rand(n, k) + 0.1
    mf, vf = torch.randn(n, k), torch.rand(n, k) + 0.1
    noise = torch.tensor(0.3)
    exact = gpt.expected_log_lik(y, mg, vg, mf, vf, noise, num_points=40)
    s = 400000
    g = mg + vg.sqrt() * torch.randn(s, n, k)
    f = mf + vf.sqrt() * torch.randn(s, n, k)
    mean = (torch.sigmoid(g) * f).sum(-1)
    mc = (-0.5 * ((y - mean) ** 2 / noise + math.log(2 * math.pi) + torch.log(noise))).mean(0)
    assert torch.allclose(exact, mc, rtol=1e-2, atol=1e-2)


def test_sgpr_bound_equals_exact_marginal_when_z_equals_x():
    torch.manual_seed(1)
    x = torch.linspace(0, 1, 30).reshape(-1, 1)
    y = torch.sin(6 * x) + 0.1 * torch.randn(30, 1)
    kernels = [gpt.MaternSpectralMixtureKernel([1.], [1.], 0.3), gpt.MaternSpectralMixtureKernel([3.], [1.], 0.3)]
    m = gpt.SGPRSS(x, y, x, kernels, noise_var=0.05, jitter=1e-10)
    K = sum(k(x).to_dense() for k in kernels) + 0.05 * torch.eye(30)
    exact = torch.distributions.MultivariateNormal(torch.zeros(30), K).log_prob(y.reshape(-1))
    assert abs(m.bound().item() - exact.item()) < 1e-4
    # sources add up to the mixture posterior mean
    means, _ = m.predict_sources(x)
    mean_f, _ = m.predict_f(x)
    assert np.allclose(sum(means), mean_f, atol=1e-4)


def test_pdgp_runs():
    x = np.linspace(0, 0.1, 400).reshape(-1, 1)
    y = np.sin(2 * np.pi * 50 * x) * np.exp(-10 * x)
    (za, zc), _ = gpt.utils.init_liv(x, y, win_size=5, thres=0.01)
    kact = gpt.MaternSpectralMixtureKernel([0.], [1.], lengthscale=0.1)
    kcom = gpt.MaternSpectralMixtureKernel([50.], [1.], lengthscale=1.)
    m = gpt.Pdgp(x, y, za, zc, [kact], [kcom])
    hist = m.fit(maxiter=50, lr=0.01, minibatch_size=100, verbose=0)
    assert np.isfinite(hist).all()
    out = m.predict(x)
    assert all(o.shape == (400, 1) for o in out)

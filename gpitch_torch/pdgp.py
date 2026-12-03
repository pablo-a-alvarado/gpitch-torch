"""Pitch detection Gaussian process (PDGP), GPyTorch version of ``gpitch.pdgp.Pdgp``.

For K pitches the model has 2K sparse variational GPs: an activation g_k
and a component f_k per pitch, with

    y(t) = sum_k nlinfun(g_k(t)) * f_k(t) + noise.

Each GP uses a whitened variational strategy with inducing points
(``gpytorch.variational.VariationalStrategy``), as in the original. The ELBO
is maximised with Adam on random minibatches.
"""
import numpy as np
import torch
import gpytorch
from gpytorch.constraints import Positive

from .likelihoods import expected_log_lik


class _SVGP(gpytorch.models.ApproximateGP):
    """One sparse variational GP with zero mean."""

    def __init__(self, inducing_points, kernel, learn_inducing_locations=False):
        inducing_points = torch.as_tensor(inducing_points, dtype=torch.get_default_dtype()).reshape(-1, 1)
        q_u = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, q_u, learn_inducing_locations=learn_inducing_locations)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def _as_list(obj):
    return list(obj) if isinstance(obj, (list, tuple)) else [obj]


class Pdgp(gpytorch.Module):
    """Pitch detection GP.

    Args:
        x, y: time (N, 1) and signal (N, 1) arrays.
        z_act, z_com: inducing inputs for activations and components, one array per pitch.
        kern_act, kern_com: GPyTorch kernels for activations and components, one per pitch.
        nlinfun: squashing function for activations (default: logistic).
        noise_var: initial noise variance.
        learn_inducing_locations: GPitch's demos keep them fixed (default False).
        num_gh_points: Gauss-Hermite points for the likelihood expectations.
    """

    def __init__(self, x, y, z_act, z_com, kern_act, kern_com, nlinfun=torch.sigmoid,
                 noise_var=1.0, learn_inducing_locations=False, num_gh_points=20):
        super().__init__()
        dtype = torch.get_default_dtype()
        self.x = torch.as_tensor(x, dtype=dtype).reshape(-1, 1)
        self.y = torch.as_tensor(y, dtype=dtype).reshape(-1)
        z_act, z_com = _as_list(z_act), _as_list(z_com)
        kern_act, kern_com = _as_list(kern_act), _as_list(kern_com)
        if not (len(z_act) == len(z_com) == len(kern_act) == len(kern_com)):
            raise ValueError("need one inducing set and one kernel per pitch, for both activations and components")
        self.num_sources = len(kern_act)
        self.nlinfun = nlinfun
        self.num_gh_points = num_gh_points

        self.act = torch.nn.ModuleList(
            [_SVGP(z, k, learn_inducing_locations) for z, k in zip(z_act, kern_act)])
        self.com = torch.nn.ModuleList(
            [_SVGP(z, k, learn_inducing_locations) for z, k in zip(z_com, kern_com)])

        self.register_parameter("raw_noise", torch.nn.Parameter(torch.zeros(1)))
        self.register_constraint("raw_noise", Positive())
        self.noise_var = noise_var

    @property
    def noise_var(self):
        return self.raw_noise_constraint.transform(self.raw_noise)

    @noise_var.setter
    def noise_var(self, value):
        value = torch.as_tensor(value, dtype=self.raw_noise.dtype).reshape(1)
        self.initialize(raw_noise=self.raw_noise_constraint.inverse_transform(value))

    # ------------------------------------------------------------------
    def _marginals(self, x):
        qa = [gp(x) for gp in self.act]
        qc = [gp(x) for gp in self.com]
        mean_a = torch.stack([q.mean for q in qa], -1)
        var_a = torch.stack([q.variance for q in qa], -1)
        mean_c = torch.stack([q.mean for q in qc], -1)
        var_c = torch.stack([q.variance for q in qc], -1)
        return mean_a, var_a, mean_c, var_c

    def kl_divergence(self):
        gps = list(self.act) + list(self.com)
        return sum(gp.variational_strategy.kl_divergence() for gp in gps)

    def elbo(self, xb=None, yb=None):
        """ELBO, with the data term rescaled for a minibatch (xb, yb)."""
        if xb is None:
            xb, yb = self.x, self.y
        mean_a, var_a, mean_c, var_c = self._marginals(xb)
        var_exp = expected_log_lik(yb, mean_a, var_a, mean_c, var_c, self.noise_var,
                                   self.nlinfun, self.num_gh_points)
        scale = self.x.size(0) / xb.size(0)
        return var_exp.sum() * scale - self.kl_divergence()

    def fit(self, maxiter=1000, lr=0.005, minibatch_size=None, verbose=100, seed=0):
        """Maximise the ELBO with Adam. Returns the list of ELBO values."""
        self.train()
        n = self.x.size(0)
        minibatch_size = n if minibatch_size is None else minibatch_size
        gen = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=lr)
        history = []
        for it in range(maxiter):
            idx = torch.randint(n, (minibatch_size,), generator=gen)
            opt.zero_grad()
            loss = -self.elbo(self.x[idx], self.y[idx])
            loss.backward()
            opt.step()
            history.append(-loss.item())
            if verbose and (it + 1) % verbose == 0:
                print(f"iter {it + 1:5d}  elbo {history[-1]:.4f}  noise {self.noise_var.item():.2e}")
        self.eval()
        return history

    @torch.no_grad()
    def predict(self, xnew, batch_size=1600):
        """Posterior marginals at xnew.

        Returns numpy arrays of shape (M, K): mean and variance of the
        activations, mean and variance of the components, and the source
        estimate nlinfun(mean_act) * mean_com (as in GPitch).
        """
        self.eval()
        xnew = torch.as_tensor(xnew, dtype=self.x.dtype).reshape(-1, 1)
        outs = [self._marginals(xb) for xb in torch.split(xnew, batch_size)]
        mean_a, var_a, mean_c, var_c = [torch.cat(o, 0) for o in zip(*outs)]
        source = self.nlinfun(mean_a) * mean_c
        return tuple(t.cpu().numpy() for t in (mean_a, var_a, mean_c, var_c, source))

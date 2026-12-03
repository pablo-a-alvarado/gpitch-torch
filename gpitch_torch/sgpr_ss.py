"""Sparse GP regression for source separation, GPyTorch version of ``gpitch.sgpr_ss.SGPRSS``.

The mixture is modelled as a sum of independent GPs, one per source (pitch):

    y(t) = sum_i s_i(t) + noise,   s_i ~ GP(0, k_i).

Hyperparameters are learned with the Titsias (2009) collapsed bound of the
sparse GP. Each source is then recovered from its posterior p(s_i | y).
"""
import math

import numpy as np
import torch
import gpytorch

from gpytorch.constraints import Positive


class SGPRSS(gpytorch.Module):
    """Sparse GP regression for source separation.

    Args:
        x, y: time (N, 1) and mixture (N, 1) arrays.
        z: inducing inputs (M, 1).
        kernels: list of GPyTorch kernels, one per source.
        noise_var: initial noise variance.
        reg: weight of an L1 penalty on the kernel variances (GPitch used 1000
            when ``reg=True``; 0 disables it). Kernels must have a ``variance``.
        jitter: added to the diagonal of Kuu.
    """

    def __init__(self, x, y, z, kernels, noise_var=1.0, reg=0.0, jitter=1e-6):
        super().__init__()
        dtype = torch.get_default_dtype()
        self.x = torch.as_tensor(x, dtype=dtype).reshape(-1, 1)
        self.y = torch.as_tensor(y, dtype=dtype).reshape(-1, 1)
        self.z = torch.as_tensor(z, dtype=dtype).reshape(-1, 1)
        self.kernels = torch.nn.ModuleList(kernels)
        self.reg = reg
        self.jitter = jitter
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

    def set_data(self, x, y, z=None):
        """Swap in a new window of data (GPitch's ``reset_model``)."""
        dtype = self.x.dtype
        self.x = torch.as_tensor(x, dtype=dtype).reshape(-1, 1)
        self.y = torch.as_tensor(y, dtype=dtype).reshape(-1, 1)
        if z is not None:
            self.z = torch.as_tensor(z, dtype=dtype).reshape(-1, 1)

    # kernel helpers --------------------------------------------------------
    def _K(self, a, b=None, diag=False, which=None):
        ks = self.kernels if which is None else [self.kernels[which]]
        b = a if b is None else b
        out = [k(a, b, diag=diag) for k in ks]
        out = [o if isinstance(o, torch.Tensor) else o.to_dense() for o in out]
        return sum(out)

    def _common(self):
        x, y, z = self.x, self.y, self.z
        m = z.size(0)
        sigma2 = self.noise_var
        kuu = self._K(z) + self.jitter * torch.eye(m, dtype=x.dtype)
        kuf = self._K(z, x)
        L = torch.linalg.cholesky(kuu)
        A = torch.linalg.solve_triangular(L, kuf, upper=False) / torch.sqrt(sigma2)
        AAT = A @ A.T
        B = AAT + torch.eye(m, dtype=x.dtype)
        LB = torch.linalg.cholesky(B)
        c = torch.linalg.solve_triangular(LB, A @ y, upper=False) / torch.sqrt(sigma2)
        return L, LB, A, AAT, c

    def bound(self):
        """Collapsed lower bound on log p(y) (Titsias, 2009)."""
        n = self.x.size(0)
        sigma2 = self.noise_var
        L, LB, A, AAT, c = self._common()
        kdiag = self._K(self.x, diag=True)
        b = -0.5 * n * math.log(2 * math.pi)
        b = b - torch.log(torch.diagonal(LB)).sum()
        b = b - 0.5 * n * torch.log(sigma2)
        b = b - 0.5 * (self.y ** 2).sum() / sigma2
        b = b + 0.5 * (c ** 2).sum()
        b = b - 0.5 * kdiag.sum() / sigma2
        b = b + 0.5 * torch.diagonal(AAT).sum()
        if self.reg:
            b = b - self.reg * sum(k.variance.abs().sum() for k in self.kernels)
        return b.squeeze()

    def fit(self, maxiter=1000, lr=0.01, optimizer="adam", verbose=100):
        """Maximise the bound. ``optimizer`` is "adam" or "lbfgs"."""
        self.train()
        params = [p for p in self.parameters() if p.requires_grad]
        history = []
        if optimizer == "lbfgs":
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=maxiter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = -self.bound()
                loss.backward()
                history.append(-loss.item())
                return loss
            opt.step(closure)
        else:
            opt = torch.optim.Adam(params, lr=lr)
            for it in range(maxiter):
                opt.zero_grad()
                loss = -self.bound()
                loss.backward()
                opt.step()
                history.append(-loss.item())
                if verbose and (it + 1) % verbose == 0:
                    print(f"iter {it + 1:5d}  bound {history[-1]:.4f}  noise {self.noise_var.item():.2e}")
        self.eval()
        return history

    @torch.no_grad()
    def predict_f(self, xnew):
        """Sparse-GP predictive mean and variance of the noise-free mixture."""
        xnew = torch.as_tensor(xnew, dtype=self.x.dtype).reshape(-1, 1)
        L, LB, A, AAT, c = self._common()
        kus = self._K(self.z, xnew)
        t1 = torch.linalg.solve_triangular(L, kus, upper=False)
        t2 = torch.linalg.solve_triangular(LB, t1, upper=False)
        mean = t2.T @ c
        var = self._K(xnew, diag=True) + (t2 ** 2).sum(0) - (t1 ** 2).sum(0)
        return mean.numpy(), var.reshape(-1, 1).numpy()

    @torch.no_grad()
    def predict_sources(self, xnew):
        """Posterior mean and variance of each source at xnew, p(s_i | y).

        Uses the full (non-sparse) posterior, as in GPitch's ``predict_s``.
        Returns two lists of (M, 1) arrays.
        """
        xnew = torch.as_tensor(xnew, dtype=self.x.dtype).reshape(-1, 1)
        n = self.x.size(0)
        K = self._K(self.x) + self.noise_var * torch.eye(n, dtype=self.x.dtype)
        L = torch.linalg.cholesky(K)
        v = torch.linalg.solve_triangular(L, self.y, upper=False)
        means, variances = [], []
        for i in range(len(self.kernels)):
            A = torch.linalg.solve_triangular(L, self._K(self.x, xnew, which=i), upper=False)
            means.append((A.T @ v).numpy())
            var = self._K(xnew, diag=True, which=i) - (A ** 2).sum(0)
            variances.append(var.reshape(-1, 1).numpy())
        return means, variances

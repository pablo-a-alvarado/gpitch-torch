"""Likelihood for multi-pitch detection.

The observed signal is modelled as

    y(t) = sum_k nlinfun(g_k(t)) * f_k(t) + noise,      noise ~ N(0, sigma^2),

where f_k is the "component" GP of pitch k (quasi-periodic) and g_k is the
"activation" GP, squashed by a non-linearity (logistic by default) to give a
positive envelope. Under factorised Gaussian posteriors q(f_k) q(g_k), the
expected log-likelihood has a closed form once E[nlinfun(g)] and
E[nlinfun(g)^2] are known; those two moments are computed with 1-D
Gauss-Hermite quadrature, exactly as in GPitch's ``MpdLik``.
"""
import math

import numpy as np
import torch


def gauss_hermite_moments(mean, var, nlinfun, num_points=20):
    """Return E[h(g)] and E[h(g)^2] for g ~ N(mean, var), elementwise."""
    x, w = np.polynomial.hermite.hermgauss(num_points)
    x = torch.as_tensor(x, dtype=mean.dtype, device=mean.device)
    w = torch.as_tensor(w, dtype=mean.dtype, device=mean.device) / math.sqrt(math.pi)
    g = mean.unsqueeze(-1) + torch.sqrt(2.0 * var).unsqueeze(-1) * x
    h = nlinfun(g)
    return (h * w).sum(-1), (h ** 2 * w).sum(-1)


def expected_log_lik(y, mean_g, var_g, mean_f, var_f, noise_var, nlinfun=torch.sigmoid, num_points=20):
    """Variational expectation E_q[log p(y | f, g)] for every data point.

    Args:
        y: observations, shape (N,).
        mean_g, var_g: activation marginals, shape (N, K).
        mean_f, var_f: component marginals, shape (N, K).
        noise_var: Gaussian noise variance (scalar tensor).
    Returns:
        Tensor of shape (N,).
    """
    e1, e2 = gauss_hermite_moments(mean_g, var_g, nlinfun, num_points)
    a_k = e1 * mean_f                             # E[h(g_k) f_k]
    a = a_k.sum(-1)                               # E[sum_k h(g_k) f_k]
    b = (e2 * (var_f + mean_f ** 2)).sum(-1)      # sum_k E[h(g_k)^2 f_k^2]
    c = a ** 2 - (a_k ** 2).sum(-1)               # 2 sum_{i<j} E[.]_i E[.]_j
    return -0.5 * ((y ** 2 - 2.0 * y * a + b + c) / noise_var
                   + math.log(2.0 * math.pi) + torch.log(noise_var))

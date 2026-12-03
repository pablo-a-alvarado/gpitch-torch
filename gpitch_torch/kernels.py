"""Kernels for audio signals.

The main kernel is the Matern-1/2 spectral mixture used in GPitch: a sum of
cosines (one per partial of a musical note) multiplied by an exponential
(Matern-1/2) envelope,

    k(r) = variance * exp(-|r| / lengthscale) * sum_i energy_i * cos(2 pi frequency_i r).

This is the same covariance as GPitch's ``MercerMatern12sm``, written in its
stationary form instead of the Mercer feature form (they are identical,
because cos(a)cos(b) + sin(a)sin(b) = cos(a - b)).
"""
import math

import torch
import gpytorch
from gpytorch.constraints import Positive


class MaternSpectralMixtureKernel(gpytorch.kernels.Kernel):
    """Matern-1/2 x sum-of-cosines kernel for one pitch.

    Args:
        frequency: frequencies of the partials, in Hz (array-like, shape (P,)).
        energy: energy (weight) of each partial (array-like, shape (P,)).
        lengthscale: lengthscale of the Matern-1/2 envelope, in seconds.
        variance: overall variance of the kernel.
        learn_frequency: if False (default, as in GPitch) the frequencies are fixed.
        learn_energy: if False (default, as in GPitch) the energies are fixed.
        learn_lengthscale: if False the lengthscale is fixed.
    """

    has_lengthscale = True
    is_stationary = True

    def __init__(self, frequency, energy, lengthscale=1.0, variance=1.0,
                 learn_frequency=False, learn_energy=False, learn_lengthscale=True, **kwargs):
        super().__init__(**kwargs)
        frequency = torch.as_tensor(frequency, dtype=torch.get_default_dtype()).reshape(-1)
        energy = torch.as_tensor(energy, dtype=torch.get_default_dtype()).reshape(-1)
        if frequency.numel() != energy.numel():
            raise ValueError("frequency and energy must have the same length")
        self.num_partials = frequency.numel()

        self.register_parameter("raw_variance", torch.nn.Parameter(torch.zeros(1)))
        self.register_parameter("raw_frequency", torch.nn.Parameter(torch.zeros(self.num_partials)))
        self.register_parameter("raw_energy", torch.nn.Parameter(torch.zeros(self.num_partials)))
        self.register_constraint("raw_variance", Positive())
        self.register_constraint("raw_frequency", Positive())
        self.register_constraint("raw_energy", Positive())

        self.variance = variance
        self.frequency = frequency
        self.energy = energy
        self.lengthscale = lengthscale

        self.raw_frequency.requires_grad_(learn_frequency)
        self.raw_energy.requires_grad_(learn_energy)
        self.raw_lengthscale.requires_grad_(learn_lengthscale)

    # positive parameters -------------------------------------------------
    @property
    def variance(self):
        return self.raw_variance_constraint.transform(self.raw_variance)

    @variance.setter
    def variance(self, value):
        value = torch.as_tensor(value, dtype=self.raw_variance.dtype, device=self.raw_variance.device)
        self.initialize(raw_variance=self.raw_variance_constraint.inverse_transform(value.reshape(1)))

    @property
    def frequency(self):
        return self.raw_frequency_constraint.transform(self.raw_frequency)

    @frequency.setter
    def frequency(self, value):
        value = torch.as_tensor(value, dtype=self.raw_frequency.dtype, device=self.raw_frequency.device)
        self.initialize(raw_frequency=self.raw_frequency_constraint.inverse_transform(value.reshape(-1)))

    @property
    def energy(self):
        return self.raw_energy_constraint.transform(self.raw_energy)

    @energy.setter
    def energy(self, value):
        value = torch.as_tensor(value, dtype=self.raw_energy.dtype, device=self.raw_energy.device)
        self.initialize(raw_energy=self.raw_energy_constraint.inverse_transform(value.reshape(-1)))

    # covariance -----------------------------------------------------------
    def forward(self, x1, x2, diag=False, **params):
        r = self.covar_dist(x1, x2, diag=diag)  # |x - x'|, unscaled
        envelope = torch.exp(-r / self.lengthscale.reshape(-1)[0])
        tau = r.unsqueeze(-1)  # (..., n, m, 1) or (..., n, 1)
        partials = (self.energy * torch.cos(2.0 * math.pi * self.frequency * tau)).sum(-1)
        return self.variance * envelope * partials

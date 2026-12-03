"""GPitch-Torch: Gaussian process models for multi-pitch detection and source
separation in music signals, built on PyTorch and GPyTorch.

A port of GPitch (https://github.com/PabloAlvarado/gpitch), originally written with GPflow 0.x / TensorFlow 1.
"""
import torch

torch.set_default_dtype(torch.float64)  # audio GPs need double precision, as in GPitch

from .kernels import MaternSpectralMixtureKernel  # noqa: E402
from .likelihoods import expected_log_lik, gauss_hermite_moments  # noqa: E402
from .pdgp import Pdgp  # noqa: E402
from .sgpr_ss import SGPRSS  # noqa: E402
from .separation import separate  # noqa: E402
from . import utils  # noqa: E402

__version__ = "0.1.0"
__all__ = ["MaternSpectralMixtureKernel", "Pdgp", "SGPRSS", "separate", "utils",
           "expected_log_lik", "gauss_hermite_moments"]

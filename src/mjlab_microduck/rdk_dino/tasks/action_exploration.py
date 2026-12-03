"""Bound PPO exploration while retaining the Gaussian likelihood and mean."""

import math

import torch
from torch.distributions import Normal
from rsl_rl.modules.distribution import GaussianDistribution


class BoundedGaussianDistribution(GaussianDistribution):
    """Use the same bounded standard deviation for sampling, loss and KL.

    Project the learned parameter into its feasible range before constructing
    the distribution. Clamping only the resulting scale leaves out-of-range
    checkpoint parameters with zero gradients, permanently freezing exploration.
    Sampling, likelihood and KL use the same scale; deterministic export and
    checkpoint tensor layouts remain unchanged.
    """

    def __init__(self, output_dim, *, min_std, max_std, init_std=1., std_type="scalar"):
        if not (math.isfinite(min_std) and math.isfinite(max_std)
                and 0 < min_std <= max_std):
            raise ValueError("Exploration bounds must be finite and 0 < min <= max")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        self.min_std = min_std
        self.max_std = max_std

    def update(self, mlp_output):
        with torch.no_grad():
            if self.std_type == "scalar":
                self.std_param.clamp_(self.min_std, self.max_std)
            else:
                self.log_std_param.clamp_(math.log(self.min_std), math.log(self.max_std))
        # Each forward owns its scale so a later projection cannot invalidate
        # a still-live autograd graph (e.g. multiple actor forwards in PPO).
        std = (self.std_param.clone() if self.std_type == "scalar"
               else self.log_std_param.clone().exp())
        self._distribution = Normal(mlp_output, std.expand_as(mlp_output))

# Copyright 2019 PIQuIL - All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from qucumber import _warn_on_missing_gpu
from qucumber.utils import auto_unsqueeze_args


class LatentTransverseQBM(nn.Module):
    r"""Restricted QBM with transverse fields only on hidden units.

    This module follows QuCumber's binary visible/hidden convention. For a
    visible bit vector ``v`` and hidden unit ``j``, the hidden block is

    ``[[0, gamma_j], [gamma_j, c_j + W_j v]]``.

    The hidden trace contribution is therefore

    ``field / 2 + log(2 cosh(sqrt((field / 2)^2 + gamma_j^2)))``.

    At ``gamma = 0`` this is exactly ``softplus(field)``, so this module
    reduces to ``BinaryRBM`` in QuCumber's parameterization.
    """

    def __init__(
        self,
        num_visible,
        num_hidden=None,
        zero_weights=False,
        gpu=True,
        gamma_mean=0.01,
        gamma_scale=0.001,
    ):
        super().__init__()
        self.num_visible = int(num_visible)
        self.num_hidden = int(num_hidden) if num_hidden else self.num_visible
        self.num_pars = (
            (self.num_visible * self.num_hidden)
            + self.num_visible
            + self.num_hidden
            + self.num_hidden
        )

        _warn_on_missing_gpu(gpu)
        self.gpu = gpu and torch.cuda.is_available()
        self.device = torch.device("cuda") if self.gpu else torch.device("cpu")
        self.gamma_mean = float(gamma_mean)
        self.gamma_scale = float(gamma_scale)

        self.initialize_parameters(zero_weights=zero_weights)

    def __repr__(self):
        return (
            f"LatentTransverseQBM(num_visible={self.num_visible}, "
            f"num_hidden={self.num_hidden}, gpu={self.gpu})"
        )

    def initialize_parameters(self, zero_weights=False):
        """Randomize the QBM parameters."""
        gen_tensor = torch.zeros if zero_weights else torch.randn
        self.weights = nn.Parameter(
            (
                gen_tensor(
                    self.num_hidden,
                    self.num_visible,
                    device=self.device,
                    dtype=torch.double,
                )
                / np.sqrt(self.num_visible)
            ),
            requires_grad=False,
        )
        self.visible_bias = nn.Parameter(
            torch.zeros(self.num_visible, device=self.device, dtype=torch.double),
            requires_grad=False,
        )
        self.hidden_bias = nn.Parameter(
            torch.zeros(self.num_hidden, device=self.device, dtype=torch.double),
            requires_grad=False,
        )
        if zero_weights:
            gamma = torch.zeros(self.num_hidden, device=self.device, dtype=torch.double)
        else:
            gamma = self.gamma_mean + self.gamma_scale * torch.randn(
                self.num_hidden, device=self.device, dtype=torch.double
            )
        self.gamma = nn.Parameter(gamma, requires_grad=False)

    def _hidden_terms(self, v):
        v = v.to(self.weights)
        fields = F.linear(v, self.weights, self.hidden_bias)
        radii = torch.sqrt(0.25 * fields.pow(2) + self.gamma.pow(2))
        hidden_log_trace = 0.5 * fields + torch.logaddexp(radii, -radii)
        return fields, radii, hidden_log_trace

    @auto_unsqueeze_args()
    def effective_energy(self, v):
        """The effective energies of the given visible states."""
        v = v.to(self.weights)
        visible_bias_term = torch.matmul(v, self.visible_bias)
        _fields, _radii, hidden_log_trace = self._hidden_terms(v)
        return -(visible_bias_term + hidden_log_trace.sum(-1))

    def effective_energy_gradient(self, v, reduce=True):
        """The gradients of the effective energies for visible states."""
        v = (v.unsqueeze(0) if v.dim() < 2 else v).to(self.weights)
        fields, radii, _hidden_log_trace = self._hidden_terms(v)
        tanh_over_radius = torch.where(
            radii > 1.0e-12,
            torch.tanh(radii) / radii,
            torch.ones_like(radii),
        )
        dlog_dfield = 0.5 + 0.25 * fields * tanh_over_radius
        dlog_dgamma = self.gamma * tanh_over_radius

        if reduce:
            W_grad = -torch.matmul(dlog_dfield.transpose(0, -1), v)
            vb_grad = -torch.sum(v, 0)
            hb_grad = -torch.sum(dlog_dfield, 0)
            gamma_grad = -torch.sum(dlog_dgamma, 0)
            return parameters_to_vector([W_grad, vb_grad, hb_grad, gamma_grad])

        W_grad = -torch.einsum("...j,...k->...jk", dlog_dfield, v)
        vb_grad = -v
        hb_grad = -dlog_dfield
        gamma_grad = -dlog_dgamma
        vec = [W_grad.view(*v.shape[:-1], -1), vb_grad, hb_grad, gamma_grad]
        return torch.cat(vec, dim=-1)

    @auto_unsqueeze_args()
    def prob_v_given_h(self, h, out=None):
        """Classical RBM conditional used only for compatibility helpers."""
        return (
            torch.matmul(h, self.weights.data, out=out)
            .add_(self.visible_bias.data)
            .sigmoid_()
            .clamp_(min=0, max=1)
        )

    @auto_unsqueeze_args()
    def prob_h_given_v(self, v, out=None):
        """Return the hidden Z-basis occupancy response under the clamped QBM."""
        v = v.to(self.weights)
        fields, radii, _hidden_log_trace = self._hidden_terms(v)
        tanh_over_radius = torch.where(
            radii > 1.0e-12,
            torch.tanh(radii) / radii,
            torch.ones_like(radii),
        )
        response = 0.5 + 0.25 * fields * tanh_over_radius
        if out is not None:
            out.copy_(response)
            return out
        return response

    def sample_v_given_h(self, h, out=None):
        v = self.prob_v_given_h(h, out=out)
        v = torch.bernoulli(v, out=out)
        return v

    def sample_h_given_v(self, v, out=None):
        h = self.prob_h_given_v(v, out=out)
        h = torch.bernoulli(h, out=out)
        return h

    def gibbs_steps(self, k, initial_state, overwrite=False):
        r"""QCD negative-phase Markov steps over visible states.

        Since the transverse hidden units are analytically traced out, the
        negative chain is a visible-space local Metropolis chain targeting
        ``exp(-effective_energy(v))``. A step attempts one random bit flip per
        sample; this preserves QuCumber's CD interface while replacing RBM block
        Gibbs with a latent-QBM transition.
        """
        v = (initial_state if overwrite else initial_state.clone()).to(self.weights)
        if k <= 0:
            return v

        flat_v = v.view(-1, self.num_visible)
        for _ in range(k):
            proposal = flat_v.clone()
            flip_sites = torch.randint(
                self.num_visible,
                size=(flat_v.shape[0],),
                device=self.device,
            )
            rows = torch.arange(flat_v.shape[0], device=self.device)
            proposal[rows, flip_sites] = 1.0 - proposal[rows, flip_sites]

            log_accept = -self.effective_energy(proposal) + self.effective_energy(flat_v)
            accept = torch.log(torch.rand_like(log_accept)) < log_accept
            flat_v[accept] = proposal[accept]
        return v

    def partition(self, space):
        """Compute the visible partition function by enumeration."""
        logZ = (-self.effective_energy(space)).logsumexp(0)
        return logZ.exp()

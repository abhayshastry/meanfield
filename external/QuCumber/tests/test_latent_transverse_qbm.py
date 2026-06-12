import torch
from torch.nn.utils import parameters_to_vector

from qucumber.nn_states import PositiveWaveFunction
from qucumber.rbm import BinaryRBM, LatentTransverseQBM


def test_zero_gamma_matches_binary_rbm_effective_energy():
    rbm = BinaryRBM(4, 3, zero_weights=True, gpu=False)
    qbm = LatentTransverseQBM(4, 3, zero_weights=True, gpu=False)

    weights = torch.tensor(
        [[0.2, -0.3, 0.1, 0.4], [-0.1, 0.5, 0.2, -0.2], [0.3, 0.1, -0.4, 0.2]],
        dtype=torch.double,
    )
    visible_bias = torch.tensor([0.1, -0.2, 0.05, 0.3], dtype=torch.double)
    hidden_bias = torch.tensor([-0.4, 0.2, 0.15], dtype=torch.double)

    rbm.weights.data.copy_(weights)
    rbm.visible_bias.data.copy_(visible_bias)
    rbm.hidden_bias.data.copy_(hidden_bias)
    qbm.weights.data.copy_(weights)
    qbm.visible_bias.data.copy_(visible_bias)
    qbm.hidden_bias.data.copy_(hidden_bias)
    qbm.gamma.data.zero_()

    space = PositiveWaveFunction(4, gpu=False, module=rbm).generate_hilbert_space()
    assert torch.allclose(rbm.effective_energy(space), qbm.effective_energy(space))


def test_latent_transverse_gradient_matches_finite_difference():
    torch.manual_seed(7)
    qbm = LatentTransverseQBM(3, 2, gpu=False, gamma_mean=0.03, gamma_scale=0.01)
    samples = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        dtype=torch.double,
    )
    analytic = qbm.effective_energy_gradient(samples)
    params = list(qbm.parameters())
    theta = parameters_to_vector(params).detach().clone()
    numeric = torch.zeros_like(theta)
    eps = 1.0e-6

    def assign(vec):
        cursor = 0
        for param in params:
            n = param.numel()
            param.data.copy_(vec[cursor : cursor + n].view_as(param))
            cursor += n

    for i in range(theta.numel()):
        theta_plus = theta.clone()
        theta_minus = theta.clone()
        theta_plus[i] += eps
        theta_minus[i] -= eps
        assign(theta_plus)
        loss_plus = qbm.effective_energy(samples).sum()
        assign(theta_minus)
        loss_minus = qbm.effective_energy(samples).sum()
        numeric[i] = (loss_plus - loss_minus) / (2.0 * eps)
    assign(theta)

    assert torch.allclose(analytic, numeric, atol=2.0e-6, rtol=2.0e-6)


def test_positive_wavefunction_accepts_latent_transverse_qbm_module():
    module = LatentTransverseQBM(5, 4, gpu=False)
    nn_state = PositiveWaveFunction(5, 4, gpu=False, module=module)
    data = torch.ones(20, 5, dtype=torch.double)
    old_params = parameters_to_vector(nn_state.rbm_am.parameters()).detach().clone()

    nn_state.fit(data, epochs=1, pos_batch_size=5, neg_batch_size=5, k=2, lr=0.01)

    new_params = parameters_to_vector(nn_state.rbm_am.parameters()).detach().clone()
    assert not torch.equal(old_params, new_params)

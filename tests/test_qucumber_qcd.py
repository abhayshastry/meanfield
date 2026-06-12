import numpy as np

from qucumber_qcd.models import LatentTransverseQBMSpin, RBMSpin


def test_hidden_moments_match_matrix_debug_path():
    rng = np.random.default_rng(4)
    model = LatentTransverseQBMSpin(
        a=0.01 * rng.normal(size=4),
        b=0.01 * rng.normal(size=3),
        w=0.01 * rng.normal(size=(4, 3)),
        gamma=np.full(3, 0.01),
    )
    v = rng.choice([-1.0, 1.0], size=(6, 4))
    closed_z, closed_x = model.hidden_moments(v)
    debug_z, debug_x = model.hidden_moments_matrix_debug(v)

    assert np.allclose(closed_z, debug_z, atol=1.0e-12)
    assert np.allclose(closed_x, debug_x, atol=1.0e-12)


def test_gamma_zero_reduces_qcd_to_rbm_cd_with_shared_rng():
    rng = np.random.default_rng(5)
    a = 0.03 * rng.normal(size=5)
    b = 0.03 * rng.normal(size=4)
    w = 0.03 * rng.normal(size=(5, 4))
    v0 = rng.choice([-1.0, 1.0], size=(8, 5))
    rbm = RBMSpin(a=a.copy(), b=b.copy(), w=w.copy())
    qbm = LatentTransverseQBMSpin(
        a=a.copy(), b=b.copy(), w=w.copy(), gamma=np.zeros(4)
    )

    rbm_hprob = 0.5 * (1.0 + rbm.hidden_z_moments(v0))
    qbm_hz, qbm_hx = qbm.hidden_moments(v0)
    qbm_hprob = 0.5 * (1.0 + qbm_hz)
    assert np.allclose(rbm_hprob, qbm_hprob)
    assert np.array_equal(qbm_hx, np.zeros_like(qbm_hx))

    rbm_rng = np.random.default_rng(123)
    qbm_rng = np.random.default_rng(123)
    rbm_neg = rbm.cd_steps(v0, 10, rbm_rng)
    qbm_neg = qbm.qcd_steps(v0, 10, qbm_rng)
    assert np.array_equal(rbm_neg, qbm_neg)

    rbm_delta_pos = rbm.sufficient_statistics(v0)
    rbm_delta_neg = rbm.sufficient_statistics(rbm_neg)
    qbm_delta_pos = qbm.sufficient_statistics(v0)
    qbm_delta_neg = qbm.sufficient_statistics(qbm_neg)
    for name in ["a", "b", "w"]:
        assert np.allclose(
            rbm_delta_pos[name] - rbm_delta_neg[name],
            qbm_delta_pos[name] - qbm_delta_neg[name],
        )
    assert np.array_equal(
        qbm_delta_pos["gamma"] - qbm_delta_neg["gamma"],
        np.zeros_like(qbm.gamma),
    )

    qbm.apply_update(qbm_delta_pos, qbm_delta_neg, lr=0.1, weight_decay=0.0)
    assert np.array_equal(qbm.gamma, np.zeros_like(qbm.gamma))

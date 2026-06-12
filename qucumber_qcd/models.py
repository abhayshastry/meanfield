"""Spin-convention RBM and latent-transverse QBM models for CD/QCD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


def _log_2cosh(x: Array) -> Array:
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax))


def _tanh_over_x(x: Array) -> Array:
    return np.divide(np.tanh(x), x, out=np.ones_like(x), where=np.abs(x) > 1.0e-12)


@dataclass
class RBMSpin:
    """Classical RBM using visible/hidden spins in {-1,+1}."""

    a: Array
    b: Array
    w: Array

    @classmethod
    def random(
        cls,
        n_visible: int,
        n_hidden: int,
        *,
        seed: int,
        scale: float = 0.01,
    ) -> "RBMSpin":
        rng = np.random.default_rng(seed)
        return cls(
            a=scale * rng.normal(size=n_visible),
            b=scale * rng.normal(size=n_hidden),
            w=scale * rng.normal(size=(n_visible, n_hidden)),
        )

    @property
    def n_visible(self) -> int:
        return int(self.a.size)

    @property
    def n_hidden(self) -> int:
        return int(self.b.size)

    def hidden_field(self, v: Array) -> Array:
        return self.b[None, :] + v @ self.w

    def hidden_z_moments(self, v: Array) -> Array:
        return np.tanh(self.hidden_field(v))

    def log_unnormalized_visible_prob(self, v: Array) -> Array:
        v = np.atleast_2d(v).astype(np.float64, copy=False)
        fields = self.hidden_field(v)
        return v @ self.a + np.sum(_log_2cosh(fields), axis=1)

    def visible_prob_ratio(self, v_new: Array, v_old: Array) -> Array:
        return np.exp(
            self.log_unnormalized_visible_prob(v_new)
            - self.log_unnormalized_visible_prob(v_old)
        )

    def sqrt_visible_prob_ratio(self, v_new: Array, v_old: Array) -> Array:
        return np.exp(
            0.5
            * (
                self.log_unnormalized_visible_prob(v_new)
                - self.log_unnormalized_visible_prob(v_old)
            )
        )

    def sample_hidden_z(self, v: Array, rng: np.random.Generator) -> Array:
        p_plus = 0.5 * (1.0 + self.hidden_z_moments(v))
        return np.where(rng.random(p_plus.shape) < p_plus, 1.0, -1.0)

    def sample_visible_given_hidden(self, h: Array, rng: np.random.Generator) -> Array:
        fields = self.a[None, :] + h @ self.w.T
        p_plus = 1.0 / (1.0 + np.exp(-2.0 * fields))
        return np.where(rng.random(p_plus.shape) < p_plus, 1.0, -1.0)

    def cd_steps(self, v0: Array, k: int, rng: np.random.Generator) -> Array:
        v = v0.copy()
        for _ in range(k):
            h = self.sample_hidden_z(v, rng)
            v = self.sample_visible_given_hidden(h, rng)
        return v

    def sufficient_statistics(self, v: Array) -> dict[str, Array]:
        hz = self.hidden_z_moments(v)
        return {
            "a": np.mean(v, axis=0),
            "b": np.mean(hz, axis=0),
            "w": v.T @ hz / float(v.shape[0]),
        }

    def apply_update(
        self,
        positive: dict[str, Array],
        negative: dict[str, Array],
        *,
        lr: float,
        weight_decay: float,
    ) -> None:
        self.a += lr * (positive["a"] - negative["a"] - weight_decay * self.a)
        self.b += lr * (positive["b"] - negative["b"] - weight_decay * self.b)
        self.w += lr * (positive["w"] - negative["w"] - weight_decay * self.w)

    def parameter_summary(self) -> dict[str, float]:
        return {
            "visible_bias_norm": float(np.linalg.norm(self.a)),
            "hidden_bias_norm": float(np.linalg.norm(self.b)),
            "weight_norm": float(np.linalg.norm(self.w)),
            "gamma_mean": float("nan"),
            "gamma_min": float("nan"),
            "gamma_max": float("nan"),
        }


@dataclass
class LatentTransverseQBMSpin:
    """Latent-transverse QBM using visible spins and hidden qubits."""

    a: Array
    b: Array
    w: Array
    gamma: Array

    @classmethod
    def random(
        cls,
        n_visible: int,
        n_hidden: int,
        *,
        seed: int,
        scale: float = 0.01,
        gamma_init: float = 0.01,
    ) -> "LatentTransverseQBMSpin":
        rng = np.random.default_rng(seed)
        return cls(
            a=scale * rng.normal(size=n_visible),
            b=scale * rng.normal(size=n_hidden),
            w=scale * rng.normal(size=(n_visible, n_hidden)),
            gamma=np.full(n_hidden, gamma_init, dtype=np.float64),
        )

    @property
    def n_visible(self) -> int:
        return int(self.a.size)

    @property
    def n_hidden(self) -> int:
        return int(self.b.size)

    def hidden_field(self, v: Array) -> Array:
        return self.b[None, :] + v @ self.w

    def hidden_moments(self, v: Array) -> tuple[Array, Array]:
        fields = self.hidden_field(v)
        radii = np.sqrt(fields * fields + self.gamma[None, :] * self.gamma[None, :])
        scale = _tanh_over_x(radii)
        return fields * scale, self.gamma[None, :] * scale

    def hidden_moments_matrix_debug(self, v: Array) -> tuple[Array, Array]:
        v = np.atleast_2d(v).astype(np.float64, copy=False)
        hz = np.empty((v.shape[0], self.n_hidden), dtype=np.float64)
        hx = np.empty_like(hz)
        sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]])
        sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]])
        fields = self.hidden_field(v)
        for row in range(v.shape[0]):
            for j in range(self.n_hidden):
                block = fields[row, j] * sigma_z + self.gamma[j] * sigma_x
                evals, evecs = np.linalg.eigh(block)
                rho = (evecs * np.exp(evals)[None, :]) @ evecs.T
                rho /= np.trace(rho)
                hz[row, j] = np.trace(rho @ sigma_z)
                hx[row, j] = np.trace(rho @ sigma_x)
        return hz, hx

    def log_unnormalized_visible_prob(self, v: Array) -> Array:
        v = np.atleast_2d(v).astype(np.float64, copy=False)
        fields = self.hidden_field(v)
        radii = np.sqrt(fields * fields + self.gamma[None, :] * self.gamma[None, :])
        return v @ self.a + np.sum(_log_2cosh(radii), axis=1)

    def visible_prob_ratio(self, v_new: Array, v_old: Array) -> Array:
        return np.exp(
            self.log_unnormalized_visible_prob(v_new)
            - self.log_unnormalized_visible_prob(v_old)
        )

    def sqrt_visible_prob_ratio(self, v_new: Array, v_old: Array) -> Array:
        return np.exp(
            0.5
            * (
                self.log_unnormalized_visible_prob(v_new)
                - self.log_unnormalized_visible_prob(v_old)
            )
        )

    def sample_hidden_z(self, v: Array, rng: np.random.Generator) -> Array:
        hz, _hx = self.hidden_moments(v)
        p_plus = 0.5 * (1.0 + hz)
        return np.where(rng.random(p_plus.shape) < p_plus, 1.0, -1.0)

    def sample_visible_given_hidden(self, h: Array, rng: np.random.Generator) -> Array:
        fields = self.a[None, :] + h @ self.w.T
        p_plus = 1.0 / (1.0 + np.exp(-2.0 * fields))
        return np.where(rng.random(p_plus.shape) < p_plus, 1.0, -1.0)

    def qcd_steps(self, v0: Array, k: int, rng: np.random.Generator) -> Array:
        v = v0.copy()
        for _ in range(k):
            h = self.sample_hidden_z(v, rng)
            v = self.sample_visible_given_hidden(h, rng)
        return v

    def sufficient_statistics(self, v: Array) -> dict[str, Array]:
        hz, hx = self.hidden_moments(v)
        return {
            "a": np.mean(v, axis=0),
            "b": np.mean(hz, axis=0),
            "w": v.T @ hz / float(v.shape[0]),
            "gamma": np.mean(hx, axis=0),
        }

    def apply_update(
        self,
        positive: dict[str, Array],
        negative: dict[str, Array],
        *,
        lr: float,
        weight_decay: float,
        gamma_lr_scale: float = 1.0,
        gamma_weight_decay: float = 0.0,
    ) -> None:
        self.a += lr * (positive["a"] - negative["a"] - weight_decay * self.a)
        self.b += lr * (positive["b"] - negative["b"] - weight_decay * self.b)
        self.w += lr * (positive["w"] - negative["w"] - weight_decay * self.w)
        gamma_lr = lr * gamma_lr_scale
        self.gamma += gamma_lr * (
            positive["gamma"]
            - negative["gamma"]
            - gamma_weight_decay * self.gamma
        )

    def parameter_summary(self) -> dict[str, float]:
        return {
            "visible_bias_norm": float(np.linalg.norm(self.a)),
            "hidden_bias_norm": float(np.linalg.norm(self.b)),
            "weight_norm": float(np.linalg.norm(self.w)),
            "gamma_mean": float(np.mean(self.gamma)),
            "gamma_min": float(np.min(self.gamma)),
            "gamma_max": float(np.max(self.gamma)),
        }

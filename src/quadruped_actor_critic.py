"""Dual-Stream Perceptive Asymmetric Actor-Critic PPO architecture & ONNX export for MuJoCo Quadruped Parkour."""
from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class DualStreamPerceptiveActor(nn.Module):
    """Fuses a 55-dim proprioceptive encoder (128u) and 36-dim exteroceptive height-map/ray encoder (112u)."""

    def __init__(self, obs_dim: int = 91, action_dim: int = 17, proprio_dim: int = 55):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.proprio_dim = min(proprio_dim, obs_dim)
        self.extero_dim = max(0, obs_dim - self.proprio_dim)

        self.proprio_enc = nn.Sequential(
            nn.Linear(self.proprio_dim, 128),
            nn.ELU(),
        )
        if self.extero_dim > 0:
            self.extero_enc = nn.Sequential(
                nn.Linear(self.extero_dim, 112),
                nn.ELU(),
            )
            fused_dim = 240
        else:
            self.extero_enc = None
            fused_dim = 128

        self.head = nn.Sequential(
            nn.Linear(fused_dim, 224),
            nn.ELU(),
            nn.Linear(224, action_dim),
            nn.Tanh(),
        )
        nn.init.orthogonal_(self.head[-2].weight, gain=0.05)
        nn.init.zeros_(self.head[-2].bias)

    def forward(self, norm_obs: torch.Tensor) -> torch.Tensor:
        if self.extero_enc is not None:
            p_feat = self.proprio_enc(norm_obs[..., : self.proprio_dim])
            e_feat = self.extero_enc(norm_obs[..., self.proprio_dim :])
            feat = torch.cat([p_feat, e_feat], dim=-1)
        else:
            feat = self.proprio_enc(norm_obs)
        return self.head(feat)


class AsymmetricQuadrupedActorCritic(nn.Module):
    """Asymmetric or Symmetric PPO policy with built-in running observation normalization."""

    def __init__(
        self,
        obs_dim: int = 91,
        priv_dim: int = 100,
        action_dim: int = 17,
        hidden_dim: int = 224,
        privileged_critic: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.priv_dim = priv_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.privileged_critic = bool(privileged_critic)
        critic_in_dim = priv_dim if self.privileged_critic else obs_dim

        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_var", torch.ones(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_count", torch.tensor(1e-4, dtype=torch.float64))
        self.register_buffer("priv_mean", torch.zeros(critic_in_dim, dtype=torch.float32))
        self.register_buffer("priv_var", torch.ones(critic_in_dim, dtype=torch.float32))

        self.actor_mean = DualStreamPerceptiveActor(obs_dim=obs_dim, action_dim=action_dim, proprio_dim=55)
        init_logstd = torch.full((1, action_dim), -1.1, dtype=torch.float32)
        if action_dim > 12:
            init_logstd[0, 12:] = -0.95
        self.actor_logstd = nn.Parameter(init_logstd)

        self.critic = nn.Sequential(
            nn.Linear(critic_in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    @torch.no_grad()
    def update_obs_rms(self, obs_batch: np.ndarray, priv_batch: np.ndarray) -> None:
        """Update Welford running mean/variance statistics for actor and critic inputs."""
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.obs_mean.device)
        priv_src = priv_batch if self.privileged_critic else obs_batch
        priv_t = torch.as_tensor(priv_src, dtype=torch.float32, device=self.priv_mean.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if priv_t.ndim == 1:
            priv_t = priv_t.unsqueeze(0)
        batch_count = float(obs_t.shape[0])
        if batch_count < 1.0:
            return
        tot_count = float(self.obs_count.item()) + batch_count

        for buf_mean, buf_var, batch_t in (
            (self.obs_mean, self.obs_var, obs_t),
            (self.priv_mean, self.priv_var, priv_t),
        ):
            b_mean = batch_t.mean(dim=0)
            b_var = batch_t.var(dim=0, unbiased=False)
            delta = b_mean - buf_mean
            new_mean = buf_mean + delta * (batch_count / tot_count)
            m_a = buf_var * float(self.obs_count.item())
            m_b = b_var * batch_count
            m2 = m_a + m_b + (delta ** 2) * (float(self.obs_count.item()) * batch_count / tot_count)
            buf_mean.copy_(new_mean)
            buf_var.copy_(torch.clamp(m2 / tot_count, min=1e-4))
        self.obs_count.fill_(tot_count)

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)

    def normalize_priv(self, priv_obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((priv_obs - self.priv_mean) / torch.sqrt(self.priv_var + 1e-8), -10.0, 10.0)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_mean(self.normalize_obs(obs))

    def get_value(self, priv_obs: torch.Tensor, obs: torch.Tensor = None) -> torch.Tensor:
        critic_in = priv_obs if self.privileged_critic else (obs if obs is not None else priv_obs[..., : self.obs_dim])
        return self.critic(self.normalize_priv(critic_in)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        priv_obs: torch.Tensor,
        action: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.normalize_obs(obs))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.5, 0.25)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(priv_obs, obs)
        return action, logprob, entropy, value


class _NormalizedActorWrapper(nn.Module):
    """Self-contained ONNX wrapper baking running obs normalization into the exported graph."""

    def __init__(self, model: AsymmetricQuadrupedActorCritic):
        super().__init__()
        self.register_buffer("obs_mean", model.obs_mean.cpu().clone())
        self.register_buffer("obs_inv_std", torch.rsqrt(model.obs_var.cpu() + 1e-8))
        self.actor_mean = model.actor_mean.cpu().eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm = torch.clamp((obs - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
        return self.actor_mean(norm)


def export_quadruped_onnx(model: AsymmetricQuadrupedActorCritic, onnx_path: str) -> str:
    """Export the normalized dual-stream perceptive actor to ONNX and verify with onnxruntime."""
    import onnx
    import onnxruntime as ort

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    actor = _NormalizedActorWrapper(model).eval()
    dummy = torch.zeros((1, model.obs_dim), dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy,
        onnx_path,
        input_names=["proprio_perceptive_obs"],
        output_names=["pmtg_action_mean"],
        dynamic_axes={"proprio_perceptive_obs": {0: "batch"}, "pmtg_action_mean": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    test_in = np.random.randn(2, model.obs_dim).astype(np.float32)
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(test_in)).numpy()
    ort_out = sess.run(None, {"proprio_perceptive_obs": test_in})[0]
    np.testing.assert_allclose(ort_out, torch_out, atol=1e-5)
    return onnx_path

"""1D-CNN FiLM Receding-Horizon Diffusion Policy with Cosine DDIM & Temporal Ensembling."""
from __future__ import annotations

import math
import os
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class CosineDiffusionSchedule(nn.Module):
    """Cosine beta schedule and deterministic DDIM sampler for x0-prediction trajectory diffusion."""

    def __init__(self, num_timesteps: int = 32, s: float = 0.008):
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        steps = self.num_timesteps + 1
        t = torch.linspace(0, self.num_timesteps, steps, dtype=torch.float64) / float(self.num_timesteps)
        alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        alphas_bar = alphas_cumprod[1:].clamp(min=1e-4, max=0.9999).float()

        self.register_buffer("alphas_cumprod", alphas_bar)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_bar))

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Corrupt clean action chunk `x0` at integer timesteps `t` -> `(x_t, noise)`."""
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        soma = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sa * x0 + soma * noise, noise

    def ddim_step_from_x0(
        self,
        x_t: torch.Tensor,
        x0_pred: torch.Tensor,
        t_cur: int,
        t_next: int,
    ) -> torch.Tensor:
        """Deterministic (eta=0) DDIM update given model's direct clean chunk prediction `x0_pred`."""
        x0_c = torch.clamp(x0_pred, -1.0, 1.0)
        if t_next < 0:
            return x0_c
        ab_t = self.alphas_cumprod[t_cur]
        ab_next = self.alphas_cumprod[t_next]
        eps_pred = (x_t - torch.sqrt(ab_t) * x0_c) / torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-6))
        x_next = torch.sqrt(ab_next) * x0_c + torch.sqrt(torch.clamp(1.0 - ab_next, min=0.0)) * eps_pred
        return x_next


class FiLMTemporalResBlock1D(nn.Module):
    """1D Temporal Conv ResNet block modulated via Feature-wise Linear Modulation (FiLM)."""

    def __init__(self, channels: int = 192, cond_dim: int = 192, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, channels * 2),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = self.act(self.norm2(self.conv2(h)))
        return x + h


class QuadrupedDiffusionNet(nn.Module):
    """Dual-Stream 1D-CNN FiLM Denoiser predicting clean `T_a x 17` PMTG action chunks."""

    def __init__(
        self,
        obs_dim: int = 91,
        obs_horizon: int = 2,
        action_horizon: int = 8,
        action_dim: int = 17,
        hidden_dim: int = 192,
        proprio_dim: int = 55,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.obs_horizon = int(obs_horizon)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.proprio_dim = min(int(proprio_dim), self.obs_dim)
        self.extero_dim = max(0, self.obs_dim - self.proprio_dim)

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_var", torch.ones(self.obs_dim, dtype=torch.float32))

        self.proprio_enc = nn.Sequential(
            nn.Linear(self.obs_horizon * self.proprio_dim, 128),
            nn.ELU(),
        )
        if self.extero_dim > 0:
            self.extero_enc = nn.Sequential(
                nn.Linear(self.obs_horizon * self.extero_dim, 112),
                nn.ELU(),
            )
            fused_in = 240
        else:
            self.extero_enc = None
            fused_in = 128

        self.cond_proj = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.SiLU(),
        )
        self.time_dim = 64
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.in_conv = nn.Conv1d(self.action_dim, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [FiLMTemporalResBlock1D(hidden_dim, hidden_dim, groups=8) for _ in range(3)]
        )
        self.out_conv = nn.Conv1d(hidden_dim, self.action_dim, kernel_size=3, padding=1)
        self.out_act = nn.Tanh()

    @torch.no_grad()
    def load_obs_stats(self, obs_mean: torch.Tensor, obs_var: torch.Tensor) -> None:
        self.obs_mean.copy_(obs_mean.detach().cpu().float())
        self.obs_var.copy_(torch.clamp(obs_var.detach().cpu().float(), min=1e-4))

    def _timestep_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def encode_obs_history(self, obs_hist: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T_o, 91)` or `(B, T_o*91)` observation history with teacher RMS normalization."""
        bsz = obs_hist.shape[0]
        if obs_hist.ndim == 2:
            obs_seq = obs_hist.view(bsz, self.obs_horizon, self.obs_dim)
        else:
            obs_seq = obs_hist
        norm = torch.clamp(
            (obs_seq - self.obs_mean.view(1, 1, -1)) / torch.sqrt(self.obs_var.view(1, 1, -1) + 1e-8),
            -10.0,
            10.0,
        )
        p_flat = norm[..., : self.proprio_dim].reshape(bsz, -1)
        p_feat = self.proprio_enc(p_flat)
        if self.extero_enc is not None:
            e_flat = norm[..., self.proprio_dim :].reshape(bsz, -1)
            e_feat = self.extero_enc(e_flat)
            fused = torch.cat([p_feat, e_feat], dim=-1)
        else:
            fused = p_feat
        return self.cond_proj(fused)

    def forward(
        self,
        noisy_chunk: torch.Tensor,
        timesteps: torch.Tensor,
        obs_hist: torch.Tensor,
    ) -> torch.Tensor:
        """Predict clean `(B, T_a, 17)` action chunk from `(B, T_a, 17)` noisy chunk, `t`, `obs_hist`."""
        cond = self.encode_obs_history(obs_hist) + self.time_mlp(self._timestep_embedding(timesteps))
        x = self.in_conv(noisy_chunk.transpose(1, 2))
        for blk in self.blocks:
            x = blk(x, cond)
        out = self.out_conv(x).transpose(1, 2)
        return self.out_act(out)


class QuadrupedDiffusionController:
    """Receding-horizon DDIM trajectory sampler with temporal ensembling for 50 Hz quadruped control."""

    def __init__(
        self,
        net: QuadrupedDiffusionNet,
        schedule: Optional[CosineDiffusionSchedule] = None,
        num_ddim_steps: int = 4,
        exec_horizon: int = 2,
        ens_decay: float = 0.45,
        max_chunks: int = 3,
    ):
        self.net = net.eval()
        self.schedule = (schedule if schedule is not None else CosineDiffusionSchedule(32)).eval()
        self.num_ddim_steps = max(1, int(num_ddim_steps))
        self.exec_horizon = max(1, min(int(exec_horizon), self.net.action_horizon))
        self.ens_decay = float(ens_decay)
        self.max_chunks = max(1, int(max_chunks))

        self._obs_hist: Deque[np.ndarray] = deque(maxlen=self.net.obs_horizon)
        self._chunks: Deque[Tuple[int, np.ndarray]] = deque(maxlen=self.max_chunks)
        self._step_idx: int = 0
        self._base_seed: int = 0
        self.training: bool = False

    def reset(self, seed: int = 0) -> None:
        self._obs_hist.clear()
        self._chunks.clear()
        self._step_idx = 0
        self._base_seed = int(seed)

    def eval(self) -> "QuadrupedDiffusionController":
        self.net.eval()
        self.training = False
        return self

    def train(self, mode: bool = True) -> "QuadrupedDiffusionController":
        self.net.train(mode)
        self.training = bool(mode)
        return self

    @torch.no_grad()
    def sample_chunk_ddim(
        self,
        obs_hist_np: np.ndarray,
        seed: Optional[int] = None,
        init_noise_scale: float = 1.0,
    ) -> np.ndarray:
        """Run fast 4-step deterministic DDIM to denoise an `(action_horizon, 17)` trajectory chunk."""
        obs_t = torch.from_numpy(np.asarray(obs_hist_np, dtype=np.float32)).unsqueeze(0)
        K = self.schedule.num_timesteps
        t_seq = torch.linspace(K - 1, 0, self.num_ddim_steps).round().long().tolist()

        if seed is None:
            x_t = torch.zeros((1, self.net.action_horizon, self.net.action_dim), dtype=torch.float32)
        else:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            x_t = torch.randn(
                (1, self.net.action_horizon, self.net.action_dim),
                generator=gen,
                dtype=torch.float32,
            ) * float(init_noise_scale)

        for idx, t_cur in enumerate(t_seq):
            t_next = t_seq[idx + 1] if (idx + 1) < len(t_seq) else -1
            t_tensor = torch.full((1,), t_cur, dtype=torch.long)
            x0_pred = self.net(x_t, t_tensor, obs_t)
            x_t = self.schedule.ddim_step_from_x0(x_t, x0_pred, t_cur, t_next)
        return torch.clamp(x_t, -1.0, 1.0).squeeze(0).numpy().astype(np.float32)

    def act_deterministic(self, obs_in: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Select temporally ensembled action from overlapping denoised chunks (single obs 50 Hz API)."""
        is_tensor = isinstance(obs_in, torch.Tensor)
        obs_arr = obs_in.detach().cpu().numpy() if is_tensor else np.asarray(obs_in, dtype=np.float32)
        single_batch = obs_arr.ndim == 2 and obs_arr.shape[0] == 1
        obs_vec = obs_arr[0] if single_batch else obs_arr.reshape(-1)
        obs_vec = obs_vec.astype(np.float32, copy=True)

        while len(self._obs_hist) < self.net.obs_horizon:
            self._obs_hist.append(obs_vec.copy())
        self._obs_hist.popleft()
        self._obs_hist.append(obs_vec.copy())

        if (self._step_idx % self.exec_horizon == 0) or (len(self._chunks) == 0):
            hist_np = np.stack(list(self._obs_hist), axis=0)
            chunk = self.sample_chunk_ddim(hist_np, seed=self._base_seed + self._step_idx)
            self._chunks.append((self._step_idx, chunk))

        # Exponentially weighted temporal ensemble favoring newest denoised trajectory chunk
        valid: List[np.ndarray] = []
        weights: List[float] = []
        for idx, (start_t, ch) in enumerate(self._chunks):
            offset = self._step_idx - start_t
            if 0 <= offset < ch.shape[0]:
                age = (len(self._chunks) - 1) - idx
                valid.append(ch[offset])
                weights.append(math.exp(-self.ens_decay * float(age)))

        if valid:
            w = np.asarray(weights, dtype=np.float32)
            w = w / np.sum(w)
            act = np.sum(np.stack(valid, axis=0) * w[:, None], axis=0).astype(np.float32)
        else:
            act = self._chunks[-1][1][0].copy()

        act = np.clip(act, -1.0, 1.0).astype(np.float32)
        self._step_idx += 1
        if is_tensor:
            out_t = torch.from_numpy(act)
            return out_t.unsqueeze(0) if single_batch else out_t
        return act

    def benchmark_latency_ms(self, n_iters: int = 50) -> float:
        """Measure CPU DDIM chunk inference latency in milliseconds."""
        dummy_hist = np.zeros((self.net.obs_horizon, self.net.obs_dim), dtype=np.float32)
        for _ in range(5):
            self.sample_chunk_ddim(dummy_hist, seed=0)
        t0 = time.perf_counter()
        for i in range(max(1, int(n_iters))):
            self.sample_chunk_ddim(dummy_hist, seed=i)
        return float((time.perf_counter() - t0) * 1000.0 / max(1, int(n_iters)))

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "state_dict": self.net.state_dict(),
            "obs_dim": self.net.obs_dim,
            "obs_horizon": self.net.obs_horizon,
            "action_horizon": self.net.action_horizon,
            "action_dim": self.net.action_dim,
            "hidden_dim": self.net.hidden_dim,
            "proprio_dim": self.net.proprio_dim,
            "num_timesteps": self.schedule.num_timesteps,
            "num_ddim_steps": self.num_ddim_steps,
            "exec_horizon": self.exec_horizon,
            "ens_decay": self.ens_decay,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str) -> "QuadrupedDiffusionController":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = QuadrupedDiffusionNet(
            obs_dim=int(ckpt.get("obs_dim", 91)),
            obs_horizon=int(ckpt.get("obs_horizon", 2)),
            action_horizon=int(ckpt.get("action_horizon", 8)),
            action_dim=int(ckpt.get("action_dim", 17)),
            hidden_dim=int(ckpt.get("hidden_dim", 192)),
            proprio_dim=int(ckpt.get("proprio_dim", 55)),
        )
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        sched = CosineDiffusionSchedule(num_timesteps=int(ckpt.get("num_timesteps", 32)))
        return cls(
            net=net,
            schedule=sched,
            num_ddim_steps=int(ckpt.get("num_ddim_steps", 4)),
            exec_horizon=int(ckpt.get("exec_horizon", 2)),
            ens_decay=float(ckpt.get("ens_decay", 0.45)),
        )

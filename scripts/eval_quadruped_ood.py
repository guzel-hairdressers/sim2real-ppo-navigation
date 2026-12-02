"""Held-out (seeds 2000..2019) Nominal vs. OOD Stress evaluation with fair baselines across all 4 MuJoCo courses."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.mujoco_quadruped_env import COURSE_WAYPOINTS, MuJoCoQuadrupedEnv
from src.quadruped_actor_critic import AsymmetricQuadrupedActorCritic
from src.quadruped_diffusion import QuadrupedDiffusionController
from scripts.train_quadruped_ppo import ALL_COURSES, _bootstrap_ci, _load_ckpt


class EMASmoothedPolicy:
    """Causal low-pass EMA action-smoothing baseline wrapping a deterministic actor."""

    def __init__(self, base_agent: AsymmetricQuadrupedActorCritic, alpha: float = 0.55):
        self.base_agent = base_agent
        self.alpha = float(alpha)
        self._prev_act: Optional[np.ndarray] = None

    def reset(self, seed: Optional[int] = None) -> None:
        self._prev_act = None

    def eval(self):
        self.base_agent.eval()
        return self

    def act_deterministic(self, obs_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            raw = self.base_agent.act_deterministic(obs_t).squeeze(0).cpu().numpy().astype(np.float32)
        if self._prev_act is None:
            smoothed = raw
        else:
            smoothed = (1.0 - self.alpha) * self._prev_act + self.alpha * raw
        self._prev_act = smoothed.copy()
        return torch.from_numpy(smoothed).unsqueeze(0)


class WaypointSteeredCPGBaseline:
    """Reactive non-RL PD+CPG baseline steering yaw toward obs[9:12] waypoint guidance."""

    def reset(self, seed: Optional[int] = None) -> None:
        return None

    def step_command_and_action(self, env: MuJoCoQuadrupedEnv, obs: np.ndarray) -> np.ndarray:
        gx, gy, e_ct = float(obs[9]), float(obs[10]), float(obs[11])
        heading_err = float(np.arctan2(gy, max(0.05, gx)))
        yaw_rate = float(np.clip(2.2 * heading_err - 0.6 * e_ct, -1.2, 1.2))
        vx = float(np.clip(0.68 * (1.0 - 0.55 * min(1.0, abs(heading_err))), 0.25, 0.68))
        env.set_command(vx, 0.0, yaw_rate, target_height=0.310, manual=True)
        return np.zeros(env.action_dim, dtype=np.float32)


def evaluate_controller_regime(
    controller_name: str,
    controller: Any,
    blind_mode: bool,
    friction: float,
    payload: float,
    random_pushes: bool,
    n_episodes: int = 20,
    seed_offset: int = 2000,
    max_steps: int = 2600,
) -> Dict[str, Any]:
    """Evaluate a controller across all 4 parkour courses under exact held-out conditions."""
    per_course: Dict[str, Dict[str, Any]] = {}
    all_finishes: List[float] = []
    all_progs: List[float] = []
    all_vxs: List[float] = []
    all_rates: List[float] = []
    all_jerks: List[float] = []
    all_taus: List[float] = []

    for course in ALL_COURSES:
        env = MuJoCoQuadrupedEnv(
            course=course,
            blind_mode=blind_mode,
            domain_randomization=False,
            push_force_range=(35.0, 65.0),
            push_interval_steps=(160, 280),
            random_pushes=random_pushes,
            terminate_on_stall=True,
            max_steps=max_steps,
        )
        env.set_curriculum_scale(1.0)
        n_wp = len(COURSE_WAYPOINTS[course])

        finishes: List[float] = []
        progs: List[float] = []
        vxs: List[float] = []
        rates: List[float] = []
        jerks: List[float] = []
        taus: List[float] = []
        reasons: Dict[str, int] = {}

        for ep in range(n_episodes):
            ep_seed = int(seed_offset) + ep
            if hasattr(controller, "reset"):
                controller.reset(seed=ep_seed)
            obs, _ = env.reset(
                seed=ep_seed,
                options={
                    "nominal": True,
                    "friction": float(friction),
                    "payload": float(payload),
                    "kp_scale": 1.0,
                    "spawn_xy": (0.10, 0.00),
                    "spawn_yaw": 0.0,
                    "wp_idx": 0,
                },
            )
            env.set_physics_params(friction=float(friction), payload_mass=float(payload))

            max_wp = 0
            roof_hits = 0
            reason = "timeout"
            ep_vxs, ep_rates, ep_jerks, ep_taus = [], [], [], []
            for _ in range(max_steps):
                if isinstance(controller, WaypointSteeredCPGBaseline):
                    act = controller.step_command_and_action(env, obs)
                else:
                    with torch.no_grad():
                        obs_t = torch.from_numpy(obs).unsqueeze(0).float()
                        act = controller.act_deterministic(obs_t).squeeze(0).cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                ep_vxs.append(float(info["linvel_body"][0]))
                ep_rates.append(float(info.get("action_rate", 0.0)))
                ep_jerks.append(float(info.get("action_jerk", 0.0)))
                ep_taus.append(float(info.get("torque_rms", 0.0)))
                if info.get("roof_hit"):
                    roof_hits += 1
                if env._wp_idx > max_wp and not (max_wp == 0 and env._wp_idx > n_wp - 3):
                    max_wp = env._wp_idx
                if max_wp >= n_wp - 2 and env._wp_idx == 0:
                    reason = "FINISH" if roof_hits == 0 else "roof"
                    break
                if term:
                    if info.get("died_in_void"):
                        reason = "void"
                    elif info.get("stalled"):
                        reason = "stall"
                    elif info.get("fallen"):
                        reason = "fall"
                    else:
                        reason = "term"
                    break
                if trunc:
                    break

            fin = 1.0 if reason == "FINISH" else 0.0
            finishes.append(fin)
            reasons[reason] = reasons.get(reason, 0) + 1
            progs.append(float(env.progress_m))
            vxs.append(float(np.mean(ep_vxs)) if ep_vxs else 0.0)
            rates.append(float(np.mean(ep_rates)) if ep_rates else 0.0)
            jerks.append(float(np.mean(ep_jerks)) if ep_jerks else 0.0)
            taus.append(float(np.mean(ep_taus)) if ep_taus else 0.0)
        env.close()

        all_finishes.extend(finishes)
        all_progs.extend(progs)
        all_vxs.extend(vxs)
        all_rates.extend(rates)
        all_jerks.extend(jerks)
        all_taus.extend(taus)

        per_course[course] = {
            "n_episodes": n_episodes,
            "finish_rate": round(float(np.mean(finishes)), 4),
            "finish_ci95": _bootstrap_ci(finishes, seed=41),
            "mean_progress_m": round(float(np.mean(progs)), 2),
            "mean_vx_mps": round(float(np.mean(vxs)), 3),
            "mean_action_rate": round(float(np.mean(rates)), 3),
            "mean_action_jerk": round(float(np.mean(jerks)), 3),
            "mean_torque_rms": round(float(np.mean(taus)), 2),
            "reasons": reasons,
        }

    course_fin = [per_course[c]["finish_rate"] for c in ALL_COURSES]
    summary = {
        "n_total_episodes": len(all_finishes),
        "worst_course_finish_rate": round(float(min(course_fin)), 4),
        "mean_finish_rate": round(float(np.mean(all_finishes)), 4),
        "finish_ci95": _bootstrap_ci(all_finishes, seed=42),
        "mean_progress_m": round(float(np.mean(all_progs)), 2),
        "mean_vx_mps": round(float(np.mean(all_vxs)), 3),
        "mean_action_rate": round(float(np.mean(all_rates)), 3),
        "mean_action_jerk": round(float(np.mean(all_jerks)), 3),
        "mean_torque_rms": round(float(np.mean(all_taus)), 2),
        "per_course": per_course,
    }
    print(
        f"[{controller_name:22s}] finish={summary['mean_finish_rate']*100:5.1f}% "
        f"(min_course={summary['worst_course_finish_rate']*100:5.1f}%) "
        f"prog={summary['mean_progress_m']:5.2f}m vx={summary['mean_vx_mps']:.3f} "
        f"da={summary['mean_action_rate']:.3f} dda={summary['mean_action_jerk']:.3f} "
        f"tau={summary['mean_torque_rms']:.2f}Nm",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Held-out Nominal vs OOD Stress Quadruped Evaluation")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-offset", type=int, default=2000)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(PROJECT_ROOT, "outputs", "quadruped_ood_eval.json"),
    )
    args = parser.parse_args()

    best_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_best.pt")
    blind_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_blind.pt")
    diff_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_diffusion_best.pt")

    perceptive = _load_ckpt(best_pt, True)
    blind = _load_ckpt(blind_pt, False)
    ema_ppo = EMASmoothedPolicy(perceptive, alpha=0.55)
    diffusion = QuadrupedDiffusionController.from_checkpoint(diff_pt)
    cpg_steered = WaypointSteeredCPGBaseline()

    controllers = [
        ("perceptive_ppo", perceptive, False),
        ("ema_smoothed_ppo", ema_ppo, False),
        ("diffusion_1d_cnn", diffusion, False),
        ("blind_ppo", blind, True),
        ("waypoint_steered_cpg", cpg_steered, True),
    ]

    regimes = {
        "nominal": {"friction": 1.05, "payload": 0.0, "random_pushes": False},
        "ood_stress": {"friction": 0.45, "payload": 2.0, "random_pushes": True},
    }

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "metadata": {
            "n_episodes_per_course": int(args.episodes),
            "seed_offset": int(args.seed_offset),
            "courses": list(ALL_COURSES),
            "regimes": regimes,
            "ema_alpha": 0.55,
            "note": (
                "Held-out seeds disjoint from mid-run selection (100..119) and scenario checks (11,22,33). "
                "Existing checkpoints predate the GAE-truncation, RMS-freeze, and floor_geom_id physics fixes."
            ),
        },
        "regimes": {},
    }

    for r_name, r_cfg in regimes.items():
        print(f"\n=== Regime: {r_name} ({r_cfg}) | seeds {args.seed_offset}..{args.seed_offset + args.episodes - 1} ===", flush=True)
        results["regimes"][r_name] = {}
        for c_name, ctrl, is_blind in controllers:
            results["regimes"][r_name][c_name] = evaluate_controller_regime(
                controller_name=c_name,
                controller=ctrl,
                blind_mode=is_blind,
                friction=r_cfg["friction"],
                payload=r_cfg["payload"],
                random_pushes=r_cfg["random_pushes"],
                n_episodes=args.episodes,
                seed_offset=args.seed_offset,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved held-out OOD benchmark -> {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

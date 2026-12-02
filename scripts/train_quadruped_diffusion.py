"""Distill Smooth+Fast Perceptive PPO into a 1D-CNN Receding-Horizon Diffusion Policy + DAgger & 20-Seed Benchmark."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import deque
from typing import Deque, Dict, List, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.mujoco_quadruped_env import COURSE_TRAIN_SPAWNS, COURSE_ZONES, MuJoCoQuadrupedEnv
from scripts.train_quadruped_ppo import (
    ALL_COURSES,
    _load_ckpt,
    evaluate_full_laps,
    evaluate_policy,
)
from src.quadruped_actor_critic import AsymmetricQuadrupedActorCritic
from src.quadruped_diffusion import (
    CosineDiffusionSchedule,
    QuadrupedDiffusionController,
    QuadrupedDiffusionNet,
)


def _teacher_act(teacher: AsymmetricQuadrupedActorCritic, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return teacher.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy().astype(np.float32)


def _extract_windows_from_episode(
    obs_seq: List[np.ndarray],
    act_seq: List[np.ndarray],
    obs_horizon: int,
    action_horizon: int,
    stride: int = 1,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Slice `(T_o, 91)` obs history -> `(T_a, 17)` action chunk pairs from a clean segment."""
    n = len(act_seq)
    xs, ys = [], []
    if n < action_horizon + 2:
        return xs, ys
    for t in range(0, n - action_horizon, max(1, stride)):
        hist = [obs_seq[max(0, t - (obs_horizon - 1 - k))] for k in range(obs_horizon)]
        xs.append(np.stack(hist, axis=0).astype(np.float32))
        ys.append(np.stack(act_seq[t : t + action_horizon], axis=0).astype(np.float32))
    return xs, ys


def harvest_teacher_dataset(
    teacher: AsymmetricQuadrupedActorCritic,
    obs_horizon: int = 2,
    action_horizon: int = 8,
    max_samples: int = 65000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Harvest clean teacher demonstrations across full laps and hard parkour zones (including 1m sheer drop)."""
    rng = np.random.default_rng(seed)
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    specs: List[Tuple[str, Tuple[float, float], float, int, int, float]] = []
    for c in ALL_COURSES:
        for ep in range(8):
            mu = float(rng.uniform(0.80, 1.25)) if ep >= 2 else 1.05
            specs.append((c, (0.10, 0.00), 0.0, 0, 1600, mu))
        for z_name, (sxy, syaw, wp_i) in COURSE_ZONES[c].items():
            for _ in range(3):
                jx = float(rng.uniform(-0.08, 0.08))
                jy = float(rng.uniform(-0.06, 0.06))
                jyaw = float(rng.uniform(-0.08, 0.08))
                max_s = 380 if z_name == "sheer_drop" else 420
                specs.append((c, (sxy[0] + jx, sxy[1] + jy), syaw + jyaw, wp_i, max_s, float(rng.uniform(0.85, 1.20))))
        for (sxy, syaw, wp_i) in COURSE_TRAIN_SPAWNS[c]:
            specs.append((c, sxy, syaw, wp_i, 360, 1.05))

    env_cache: Dict[str, MuJoCoQuadrupedEnv] = {
        c: MuJoCoQuadrupedEnv(course=c, domain_randomization=False, random_pushes=False, terminate_on_stall=True, max_steps=1600)
        for c in ALL_COURSES
    }

    for idx, (course, sxy, syaw, wp_i, max_s, mu) in enumerate(specs):
        if len(all_x) >= max_samples:
            break
        env = env_cache[course]
        env.set_curriculum_scale(1.0)
        obs, _ = env.reset(
            seed=5000 + idx,
            options={"nominal": True, "friction": mu, "payload": 0.0, "kp_scale": 1.0, "spawn_xy": sxy, "spawn_yaw": syaw, "wp_idx": wp_i},
        )
        ep_obs: List[np.ndarray] = []
        ep_act: List[np.ndarray] = []
        failed = False
        roof_hits = 0
        for _ in range(max_s):
            act = _teacher_act(teacher, obs)
            ep_obs.append(obs.copy())
            ep_act.append(act.copy())
            obs, _, term, trunc, info = env.step(act)
            if info.get("roof_hit"):
                roof_hits += 1
            if term:
                failed = True
                break
            if trunc:
                break

        # Drop final pre-failure frames if the episode terminated early; retain clean trajectories
        keep_n = len(ep_act) - (30 if failed else 0)
        if keep_n >= action_horizon + 12 and roof_hits <= 2:
            stride = 2 if len(all_x) > max_samples * 0.6 else 1
            xs, ys = _extract_windows_from_episode(ep_obs[:keep_n], ep_act[:keep_n], obs_horizon, action_horizon, stride=stride)
            all_x.extend(xs)
            all_y.extend(ys)

    for e in env_cache.values():
        e.close()

    x_arr = np.stack(all_x[:max_samples], axis=0).astype(np.float32)
    y_arr = np.stack(all_y[:max_samples], axis=0).astype(np.float32)
    return x_arr, y_arr


def collect_dagger_rollouts(
    controller: QuadrupedDiffusionController,
    teacher: AsymmetricQuadrupedActorCritic,
    n_per_course: int = 8,
    max_samples: int = 24000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Diffusion controller on all 4 courses and query teacher's 8-step action chunks at visited states."""
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    obs_h = controller.net.obs_horizon
    act_h = controller.net.action_horizon

    for course in ALL_COURSES:
        env = MuJoCoQuadrupedEnv(course=course, domain_randomization=False, random_pushes=False, terminate_on_stall=True, max_steps=1100)
        branch_env = MuJoCoQuadrupedEnv(course=course, domain_randomization=False, random_pushes=False, terminate_on_stall=True, max_steps=64)
        env.set_curriculum_scale(1.0)
        branch_env.set_curriculum_scale(1.0)

        for ep in range(n_per_course):
            if len(all_x) >= max_samples:
                break
            if ep < 5:
                sxy, syaw, wp_i = (0.10, 0.00), 0.0, 0
            else:
                zones = list(COURSE_ZONES[course].values())
                sxy, syaw, wp_i = zones[ep % len(zones)]
            obs, _ = env.reset(
                seed=8000 + ep,
                options={"nominal": True, "spawn_xy": sxy, "spawn_yaw": syaw, "wp_idx": wp_i},
            )
            controller.reset(seed=8000 + ep)
            hist_q: Deque[np.ndarray] = deque(maxlen=obs_h)
            for _ in range(obs_h):
                hist_q.append(obs.copy())

            for s in range(950):
                hist_q.append(obs.copy())
                # Periodically label state with a clean 8-step teacher recovery chunk
                if s % 4 == 0 and len(all_x) < max_samples:
                    branch_env.reset(seed=1, options={"nominal": True, "spawn_xy": (0.10, 0.00), "spawn_yaw": 0.0})
                    branch_env.data.qpos[:] = env.data.qpos[:]
                    branch_env.data.qvel[:] = env.data.qvel[:]
                    branch_env.target_height = env.target_height
                    branch_env.step_lift = env.step_lift
                    branch_env.rear_step_lift = env.rear_step_lift
                    branch_env.command[:] = env.command[:]
                    branch_env.filtered_joint_act[:] = env.filtered_joint_act[:]
                    branch_env.prev_action[:] = env.prev_action[:]
                    branch_env.prev_prev_action[:] = env.prev_prev_action[:]
                    branch_env.prev_qd[:] = env.prev_qd[:]
                    branch_env.gait_phase = env.gait_phase
                    branch_env._wp_idx = env._wp_idx
                    branch_env._last_valid_ground_z = env._last_valid_ground_z
                    branch_env._prev_valid_ground = env._prev_valid_ground
                    branch_env._pancake_steps = env._pancake_steps
                    branch_env._air_drop_peak_dz = env._air_drop_peak_dz
                    branch_env._pending_drop_land = env._pending_drop_land
                    branch_env._post_land_steps = env._post_land_steps
                    branch_env._stall_ref_pos[:] = env._stall_ref_pos[:]
                    branch_env._stall_steps = env._stall_steps
                    branch_env._signed_progress_m = env._signed_progress_m
                    branch_env._best_progress_m = env._best_progress_m
                    branch_env.progress_m = env.progress_m
                    branch_env.step_count = env.step_count
                    branch_env.last_torques[:] = env.last_torques[:]
                    mujoco.mj_forward(branch_env.model, branch_env.data)
                    b_obs = obs.copy()
                    b_chunk: List[np.ndarray] = []
                    ok = True
                    for _ in range(act_h):
                        t_act = _teacher_act(teacher, b_obs)
                        b_chunk.append(t_act)
                        b_obs, _, b_term, _, b_info = branch_env.step(t_act)
                        if b_term or b_info.get("roof_hit"):
                            ok = False
                            break
                    if ok and len(b_chunk) == act_h:
                        all_x.append(np.stack(list(hist_q), axis=0).astype(np.float32))
                        all_y.append(np.stack(b_chunk, axis=0).astype(np.float32))

                d_act = controller.act_deterministic(obs)
                obs, _, term, trunc, _ = env.step(d_act)
                if term or trunc:
                    break
        env.close()
        branch_env.close()

    if not all_x:
        return np.zeros((0, obs_h, controller.net.obs_dim), dtype=np.float32), np.zeros((0, act_h, controller.net.action_dim), dtype=np.float32)
    return np.stack(all_x[:max_samples], axis=0).astype(np.float32), np.stack(all_y[:max_samples], axis=0).astype(np.float32)


def train_diffusion_epochs(
    net: QuadrupedDiffusionNet,
    schedule: CosineDiffusionSchedule,
    x_data: np.ndarray,
    y_data: np.ndarray,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 5e-4,
    ema_decay: float = 0.995,
    tag: str = "STAGE2",
) -> Tuple[QuadrupedDiffusionNet, QuadrupedDiffusionController]:
    """Train `QuadrupedDiffusionNet` with cosine DDPM noise corruption, x0-loss, temporal smoothness & EMA."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = net.to(device)
    schedule_dev = copy.deepcopy(schedule).to(device)
    ema_net = copy.deepcopy(net).to(device).eval()

    x_t_all = torch.from_numpy(x_data).to(device)
    y_t_all = torch.from_numpy(y_data).to(device)
    n_samples = int(x_t_all.shape[0])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    K = schedule.num_timesteps
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_samples, device=device)
        tot_loss = 0.0
        n_b = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_t_all[idx]
            by = y_t_all[idx]
            bsz = bx.shape[0]
            t_idx = torch.randint(0, K, (bsz,), device=device, dtype=torch.long)
            noisy_y, _ = schedule_dev.q_sample(by, t_idx)
            pred_x0 = net(noisy_y, t_idx, bx)
            mse_loss = F.mse_loss(pred_x0, by)
            smooth_loss = F.mse_loss(pred_x0[:, 1:] - pred_x0[:, :-1], by[:, 1:] - by[:, :-1])
            loss = mse_loss + 0.10 * smooth_loss

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_net.parameters(), net.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"[{tag}@{device.type}] epoch={ep:3d}/{epochs} loss={tot_loss / max(1, n_b):.5f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    net.cpu()
    ema_cpu = copy.deepcopy(ema_net).cpu().eval()
    ctrl = QuadrupedDiffusionController(ema_cpu, schedule=schedule.cpu(), num_ddim_steps=4, exec_horizon=2, ens_decay=0.45)
    return ema_cpu, ctrl


def main():
    parser = argparse.ArgumentParser(description="Distill Smooth+Fast Perceptive PPO into 1D-CNN Diffusion Policy")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--dagger-epochs", type=int, default=45)
    parser.add_argument("--max-samples", type=int, default=65000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    best_ppo_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_best.pt")
    diff_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_diffusion_best.pt")
    eval_json = os.path.join(PROJECT_ROOT, "outputs", "quadruped_parkour_eval.json")
    compat_json = os.path.join(PROJECT_ROOT, "outputs", "quadruped_push_recovery_eval.json")

    torch.manual_seed(42)
    np.random.seed(42)

    if args.eval_only and os.path.exists(diff_pt):
        ctrl = QuadrupedDiffusionController.from_checkpoint(diff_pt)
    else:
        teacher = _load_ckpt(best_ppo_pt, True)
        print("=== Stage 1: Harvesting Clean Teacher Trajectory Chunks ===", flush=True)
        t_harv = time.perf_counter()
        x_train, y_train = harvest_teacher_dataset(teacher, obs_horizon=2, action_horizon=8, max_samples=args.max_samples)
        print(f"Harvested {len(x_train)} clean (obs_hist={x_train.shape[1:]}) -> (chunk={y_train.shape[1:]}) windows in {time.perf_counter()-t_harv:.1f}s", flush=True)

        schedule = CosineDiffusionSchedule(num_timesteps=32)
        net = QuadrupedDiffusionNet(obs_dim=91, obs_horizon=2, action_horizon=8, action_dim=17, hidden_dim=192, proprio_dim=55)
        net.load_obs_stats(teacher.obs_mean, teacher.obs_var)

        print("=== Stage 2: Training 1D-CNN FiLM Trajectory Diffusion Policy ===", flush=True)
        ema_net, ctrl = train_diffusion_epochs(net, schedule, x_train, y_train, epochs=args.epochs, batch_size=512, lr=6e-4, tag="DIFF-BC")
        print("  [STAGE 2 CHECKPOINT EVAL (5 val seeds)]", flush=True)
        laps2, min2, avg2 = evaluate_full_laps(ctrl, blind_mode=False, n_episodes=5, seed_offset=100)
        best_score = 150.0 * min2 + 80.0 * avg2
        ctrl.save(
            diff_pt,
            extra={
                "stage": "bc",
                "lap5_min": min2,
                "lap5_avg": avg2,
                "train_windows": int(len(x_train)),
                "dagger_windows": 0,
            },
        )

        print("=== Stage 3: 1-Round DAgger Recovery Refinement ===", flush=True)
        x_dag, y_dag = collect_dagger_rollouts(ctrl, teacher, n_per_course=8, max_samples=22000)
        print(f"Collected {len(x_dag)} DAgger recovery windows across all 4 courses", flush=True)
        if len(x_dag) > 500:
            x_mix = np.concatenate([x_train, x_dag, x_dag], axis=0)
            y_mix = np.concatenate([y_train, y_dag, y_dag], axis=0)
            _, ctrl_dag = train_diffusion_epochs(ema_net, schedule, x_mix, y_mix, epochs=args.dagger_epochs, batch_size=512, lr=3e-4, tag="DIFF-DAGGER")
            print("  [STAGE 3 DAGGER CHECKPOINT EVAL (5 val seeds)]", flush=True)
            _, min3, avg3 = evaluate_full_laps(ctrl_dag, blind_mode=False, n_episodes=5, seed_offset=100)
            score3 = 150.0 * min3 + 80.0 * avg3
            if score3 >= best_score:
                ctrl = ctrl_dag
                ctrl.save(
                    diff_pt,
                    extra={
                        "stage": "dagger",
                        "lap5_min": min3,
                        "lap5_avg": avg3,
                        "train_windows": int(len(x_train)),
                        "dagger_windows": int(len(x_dag)),
                    },
                )
                print(f"Promoted DAgger Diffusion checkpoint (min={min3*100:.0f}%, avg={avg3*100:.0f}%)", flush=True)
            else:
                ctrl = QuadrupedDiffusionController.from_checkpoint(diff_pt)
                print(f"Kept Stage-2 Diffusion checkpoint (min={min2*100:.0f}%, avg={avg2*100:.0f}%)", flush=True)

    lat_ms = ctrl.benchmark_latency_ms(40)
    print(f"\n=== Diffusion {args.episodes}-Seed Held-Out Benchmark (DDIM 4-step latency={lat_ms:.2f} ms/chunk) ===", flush=True)
    laps_d, d_min, d_avg = evaluate_full_laps(ctrl, blind_mode=False, n_episodes=args.episodes, seed_offset=2000)
    scen_d = evaluate_policy("Diffusion 1D-CNN", ctrl, blind_mode=False, n_episodes=args.episodes, seed_offset=2000)

    if os.path.exists(eval_json):
        with open(eval_json, "r") as f:
            report = json.load(f)
    else:
        report = {"metadata": {}, "full_lap_eval": {}}

    report.setdefault("metadata", {})
    report["metadata"]["diffusion_obs_horizon"] = int(ctrl.net.obs_horizon)
    report["metadata"]["diffusion_action_horizon"] = int(ctrl.net.action_horizon)
    report["metadata"]["diffusion_exec_horizon"] = int(ctrl.exec_horizon)
    report["metadata"]["diffusion_ddim_steps"] = int(ctrl.num_ddim_steps)
    report["metadata"]["diffusion_chunk_latency_ms"] = round(lat_ms, 2)
    report.setdefault("full_lap_eval", {})["perceptive_diffusion_policy"] = laps_d
    report["perceptive_diffusion_policy"] = scen_d

    for out_p in (eval_json, compat_json):
        with open(out_p, "w") as f:
            json.dump(report, f, indent=2)
    print(
        f"SUMMARY DIFFUSION -> min={d_min*100:.1f}% avg={d_avg*100:.1f}% | latency={lat_ms:.2f} ms | merged into {eval_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()

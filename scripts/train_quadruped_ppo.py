"""Train & evaluate End-to-End Perceptive Parkour PPO vs Blind PPO across 4 hard MuJoCo void & vertical courses."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.mujoco_quadruped_env import COURSE_TRAIN_SPAWNS, COURSE_WAYPOINTS, MuJoCoQuadrupedEnv
from src.quadruped_actor_critic import AsymmetricQuadrupedActorCritic, export_quadruped_onnx


ALL_COURSES = ("void_parkour", "staggered_tower", "full_gauntlet", "hurdle_tunnel")


def _make_training_courses(n_envs: int = 16, weights: Optional[List[int]] = None) -> List[str]:
    """Distribute parallel envs across all 4 courses (equal 4/4/4/4 default or weighted for fine-tuning)."""
    if not weights or len(weights) != len(ALL_COURSES):
        return [ALL_COURSES[i % len(ALL_COURSES)] for i in range(n_envs)]
    pool: List[str] = []
    for c, w in zip(ALL_COURSES, weights):
        pool.extend([c] * max(1, int(w)))
    return [pool[i % len(pool)] for i in range(n_envs)]


def evaluate_full_laps(
    agent: Optional[AsymmetricQuadrupedActorCritic],
    blind_mode: bool = False,
    n_episodes: int = 5,
    max_steps: int = 2600,
    quiet: bool = False,
    seed_offset: int = 100,
):
    """Evaluate complete end-to-end laps starting at (0.10, 0.00) on ALL 4 courses at full 1.0x scale."""
    was_training = agent.training if agent is not None else False
    if agent is not None:
        agent.eval()

    per_course: Dict[str, Dict[str, object]] = {}
    for course in ALL_COURSES:
        env = MuJoCoQuadrupedEnv(
            course=course,
            blind_mode=blind_mode,
            domain_randomization=False,
            random_pushes=False,
            terminate_on_stall=True,
            max_steps=max_steps,
        )
        env.set_curriculum_scale(1.0)
        n_wp = len(COURSE_WAYPOINTS[course])
        finishes: List[float] = []
        roof_clears: List[float] = []
        reasons: Dict[str, int] = {}
        fail_wps: Dict[int, int] = {}
        progresses: List[float] = []
        lap_steps: List[int] = []
        lap_vxs: List[float] = []
        lap_rates: List[float] = []
        lap_jerks: List[float] = []
        lap_taus: List[float] = []

        for ep in range(n_episodes):
            ep_seed = int(seed_offset) + ep
            if agent is not None and hasattr(agent, "reset"):
                agent.reset(seed=ep_seed)
            obs, _ = env.reset(
                seed=ep_seed,
                options={"nominal": True, "spawn_xy": (0.10, 0.00), "spawn_yaw": 0.0, "wp_idx": 0},
            )
            if agent is None:
                env.set_command(0.65, 0.0, 0.0, target_height=0.310, manual=True)
            max_wp = 0
            roof_hits = 0
            reason = "timeout"
            steps_used = 0
            ep_vxs: List[float] = []
            ep_rates: List[float] = []
            ep_jerks: List[float] = []
            ep_taus: List[float] = []
            for _ in range(max_steps):
                if agent is None:
                    act = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    with torch.no_grad():
                        act = agent.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy()
                obs, _, term, trunc, info = env.step(act)
                steps_used += 1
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
            roof_clears.append(1.0 if roof_hits == 0 else 0.0)
            reasons[reason] = reasons.get(reason, 0) + 1
            if fin < 0.5:
                fail_wps[int(env._wp_idx)] = fail_wps.get(int(env._wp_idx), 0) + 1
            progresses.append(float(env.progress_m))
            lap_steps.append(steps_used)
            lap_vxs.append(float(np.mean(ep_vxs)) if ep_vxs else 0.0)
            lap_rates.append(float(np.mean(ep_rates)) if ep_rates else 0.0)
            lap_jerks.append(float(np.mean(ep_jerks)) if ep_jerks else 0.0)
            lap_taus.append(float(np.mean(ep_taus)) if ep_taus else 0.0)
        env.close()

        top_fail_wp = max(fail_wps.items(), key=lambda kv: kv[1]) if fail_wps else None
        per_course[course] = {
            "n_episodes": n_episodes,
            "finish_rate": round(float(np.mean(finishes)), 4),
            "finish_ci95": _bootstrap_ci(finishes, seed=31),
            "clean_roof_rate": round(float(np.mean(roof_clears)), 4),
            "mean_progress_m": round(float(np.mean(progresses)), 2),
            "mean_steps": round(float(np.mean(lap_steps)), 1),
            "mean_vx_mps": round(float(np.mean(lap_vxs)), 3),
            "mean_action_rate": round(float(np.mean(lap_rates)), 3),
            "mean_action_jerk": round(float(np.mean(lap_jerks)), 3),
            "mean_torque_rms": round(float(np.mean(lap_taus)), 2),
            "reasons": reasons,
            "top_fail_wp": list(top_fail_wp) if top_fail_wp else None,
        }
        if not quiet:
            top_s = f"wp={top_fail_wp[0]}({top_fail_wp[1]})" if top_fail_wp else "none"
            print(
                f"    [LAP {course:16s}] finish={per_course[course]['finish_rate']*100:5.1f}% "
                f"prog={per_course[course]['mean_progress_m']:5.1f}m vx={per_course[course]['mean_vx_mps']:4.2f} "
                f"da={per_course[course]['mean_action_rate']:4.2f} dda={per_course[course]['mean_action_jerk']:4.2f} "
                f"reasons={reasons} top_fail={top_s}",
                flush=True,
            )

    if was_training and agent is not None:
        agent.train()
    rates = [float(per_course[c]["finish_rate"]) for c in ALL_COURSES]
    return per_course, float(min(rates)), float(np.mean(rates))


def _quick_parkour_eval_score(agent: AsymmetricQuadrupedActorCritic, blind_mode: bool) -> float:
    """Multi-seed (11,22,33) full-scale (1.0x) selector across voids, staggered 64cm climb, 80cm 5-step tower, stepping stones, 32cm tight-tread wall, and tunnel."""
    checks = [
        ("void_parkour", (0.85, 0.00), 0.0, 0, 420, "voids"),
        ("void_parkour", (4.70, 0.00), 0.0, 3, 550, "stag_vert"),
        ("staggered_tower", (0.65, 0.00), 0.0, 0, 780, "tower_80cm"),
        ("staggered_tower", (7.10, 0.00), 0.0, 8, 300, "sheer_drop_1m"),
        ("staggered_tower", (9.80, 0.00), 0.0, 9, 360, "stones"),
        ("hurdle_tunnel", (2.65, 0.00), 0.0, 1, 360, "wall32"),
        ("hurdle_tunnel", (5.20, 0.00), 0.0, 2, 320, "tunnel"),
    ]
    eval_seeds = (11, 22, 33)
    was_training = agent.training
    agent.eval()
    total_score = 0.0
    for course, sxy, syaw, wp_i, max_s, tag in checks:
        env = MuJoCoQuadrupedEnv(
            course=course,
            blind_mode=blind_mode,
            domain_randomization=False,
            random_pushes=False,
            terminate_on_stall=True,
            max_steps=max_s,
        )
        env.set_curriculum_scale(1.0)
        zone_scores: List[float] = []
        for sd in eval_seeds:
            obs, _ = env.reset(
                seed=sd,
                options={"nominal": True, "spawn_xy": sxy, "spawn_yaw": syaw, "wp_idx": wp_i},
            )
            peak_z = 0.0
            roof_hits = 0
            wall_hits = 0
            max_x = float(sxy[0])
            settled_steps = 0
            failed = False
            for _ in range(max_s):
                with torch.no_grad():
                    act = agent.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy()
                obs, _, term, trunc, info = env.step(act)
                peak_z = max(peak_z, float(info["trunk_height"]))
                px_now = float(info["trunk_pos"][0])
                max_x = max(max_x, px_now)
                if info.get("roof_hit"):
                    roof_hits += 1
                if info.get("wall_hit"):
                    wall_hits += 1
                if term:
                    failed = True
                    break
                settled_ok = abs(float(info["gravity_body"][2])) > 0.70
                if tag == "voids" and px_now > 3.60 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "stag_vert" and peak_z >= 0.58 and px_now > 8.50 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "tower_80cm" and peak_z >= 1.22 and px_now > 8.80 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "sheer_drop_1m" and px_now > 9.25 and float(info["trunk_height"]) < 0.55 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "stones" and px_now > 12.15 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "wall32" and peak_z >= 0.46 and px_now > 4.95 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif tag == "tunnel" and max_x > 9.45:
                    break
                else:
                    settled_steps = 0
                if trunc:
                    break
            end_x = float(env.data.qpos[0])
            prog = float(env.progress_m)

            sc = min(prog, 6.0)
            if not failed:
                sc += 4.0
            if tag == "voids" and not failed and end_x > 3.60:
                sc += 10.0
            elif tag == "stag_vert" and not failed and peak_z >= 0.58 and end_x > 8.50:
                sc += 12.0
            elif tag == "tower_80cm" and not failed and peak_z >= 1.22 and end_x > 8.80:
                sc += 14.0
            elif tag == "sheer_drop_1m" and not failed and float(env.data.qpos[2]) < 0.55 and end_x > 9.25:
                sc += 14.0
            elif tag == "stones" and not failed and end_x > 12.15:
                sc += 10.0
            elif tag == "wall32" and not failed and peak_z >= 0.46 and end_x > 4.95:
                sc += 10.0
            elif tag == "tunnel":
                sc -= 0.5 * roof_hits
                if not failed and max_x > 9.45 and roof_hits == 0:
                    sc += 10.0
            zone_scores.append(sc)
        env.close()
        total_score += float(np.mean(zone_scores))
    if was_training:
        agent.train()
    return float(total_score)


def compute_gae_with_truncation(
    rew_buf: torch.Tensor,
    val_buf: torch.Tensor,
    term_buf: torch.Tensor,
    done_buf: torch.Tensor,
    next_val: torch.Tensor,
    final_val_buf: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages & returns, bootstrapping truncated episodes from final pre-reset states."""
    rollout_steps = rew_buf.shape[0]
    adv_buf = torch.zeros_like(rew_buf)
    last_gae = torch.zeros_like(next_val)
    for t in reversed(range(rollout_steps)):
        next_v_cont = next_val if t == rollout_steps - 1 else val_buf[t + 1]
        is_done = done_buf[t] > 0.5
        bootstrap_v = torch.where(is_done, final_val_buf[t] * (1.0 - term_buf[t]), next_v_cont)
        delta = rew_buf[t] + gamma * bootstrap_v - val_buf[t]
        last_gae = delta + gamma * gae_lambda * (1.0 - done_buf[t]) * last_gae
        adv_buf[t] = last_gae
    return adv_buf, adv_buf + val_buf


def train_ppo(
    total_steps: int = 2_000_000,
    n_envs: int = 16,
    rollout_steps: int = 256,
    blind_mode: bool = False,
    domain_randomization: bool = True,
    random_pushes: bool = True,
    privileged_critic: bool = True,
    seed: int = 42,
    save_path: str = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_best.pt"),
    resume_path: Optional[str] = None,
    course_weights: Optional[List[int]] = None,
) -> AsymmetricQuadrupedActorCritic:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    resuming = bool(resume_path and os.path.exists(resume_path))
    courses = _make_training_courses(n_envs, weights=course_weights)
    envs = [
        MuJoCoQuadrupedEnv(
            course=c,
            blind_mode=blind_mode,
            domain_randomization=domain_randomization,
            friction_range=(0.75, 1.25) if resuming else (0.35, 1.30),
            payload_range=(-0.15, 0.65) if resuming else (-0.5, 2.0),
            kp_scale_range=(0.92, 1.08) if resuming else (0.85, 1.15),
            push_force_range=(20.0, 40.0) if resuming else (35.0, 65.0),
            push_interval_steps=(320, 520) if resuming else (160, 280),
            random_pushes=random_pushes,
            terminate_off_track=True,
            terminate_on_stall=True,
            max_steps=1400 if resuming else 650,
        )
        for c in courses
    ]

    obs_dim = envs[0].obs_dim
    priv_dim = envs[0].privileged_obs_dim
    action_dim = envs[0].action_dim

    init_scale = 1.00 if resuming else 0.45
    env_scales = [init_scale] * n_envs
    fail_emas = [np.full(len(COURSE_TRAIN_SPAWNS[c]), 0.5, dtype=np.float32) for c in courses]
    obs_list, priv_list = [], []
    for idx, env in enumerate(envs):
        env.set_curriculum_scale(env_scales[idx])
        o, inf = env.reset(seed=seed + idx)
        obs_list.append(o)
        priv_list.append(inf["privileged_obs"])
    obs = np.stack(obs_list, axis=0)
    priv = np.stack(priv_list, axis=0)

    agent = AsymmetricQuadrupedActorCritic(
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        hidden_dim=224,
        privileged_critic=privileged_critic,
    ).to(device)
    prior_steps = 0
    if resuming:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ckpt["state_dict"])
        prior_steps = int(ckpt.get("train_steps", 0))
    init_lr = (1.5e-4 if blind_mode else 7.5e-5) if resuming else 3.5e-4
    min_lr = (2.5e-5 if blind_mode else 1.5e-5) if resuming else 1.0e-4
    optimizer = torch.optim.Adam(agent.parameters(), lr=init_lr, eps=1e-5)

    batch_size = n_envs * rollout_steps
    num_updates = max(1, total_steps // batch_size)
    gamma, gae_lambda = 0.99, 0.95
    clip_coef, vf_coef = 0.2, 0.5
    ent_coef = 0.0009 if resuming else 0.004

    obs_buf = torch.zeros((rollout_steps, n_envs, obs_dim), dtype=torch.float32)
    next_obs_buf = torch.zeros((rollout_steps, n_envs, obs_dim), dtype=torch.float32)
    priv_buf = torch.zeros((rollout_steps, n_envs, priv_dim), dtype=torch.float32)
    final_obs_buf = torch.zeros((rollout_steps, n_envs, obs_dim), dtype=torch.float32)
    final_priv_buf = torch.zeros((rollout_steps, n_envs, priv_dim), dtype=torch.float32)
    act_buf = torch.zeros((rollout_steps, n_envs, action_dim), dtype=torch.float32)
    logp_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32)
    rew_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32)
    term_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32)
    done_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32)
    val_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32)

    ep_returns = np.zeros(n_envs, dtype=np.float32)
    ep_lengths = np.zeros(n_envs, dtype=np.int32)
    completed_returns: List[float] = []
    completed_lengths: List[int] = []
    best_eval_score = -1e9
    t_start = time.perf_counter()

    label = "BLIND-PPO" if blind_mode else "PERCEPTIVE-PPO"
    if resuming:
        print(f"  [PRE-RESUME BASELINE CHECK @ prior_steps={prior_steps}]", flush=True)
        sc0 = _quick_parkour_eval_score(agent, blind_mode=blind_mode)
        lap_res0, min0, mean0 = evaluate_full_laps(agent, blind_mode=blind_mode, n_episodes=8)
        mean_da0 = float(np.mean([float(lap_res0[c]["mean_action_rate"]) for c in ALL_COURSES]))
        best_eval_score = 150.0 * min0 + 80.0 * mean0 + 0.05 * sc0 - 45.0 * max(0.0, mean_da0 - 0.30)
        print(
            f"  [PRE-RESUME] lap_min={min0*100:.0f}% lap_avg={mean0*100:.0f}% da={mean_da0:.2f} sc={sc0:.1f} best_eval_score={best_eval_score:.3f}",
            flush=True,
        )
    reset_best_at_full = resuming
    for update in range(1, num_updates + 1):
        update_frac = float(update) / max(1, num_updates)
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = max(min_lr, init_lr * frac)
        min_floor = 1.00 if resuming else (0.45 if update_frac < 0.08 else min(1.00, 0.45 + 0.55 * (update_frac - 0.08) / 0.20))
        if not reset_best_at_full and float(np.mean(env_scales)) >= 0.99:
            best_eval_score = -1e9
            reset_best_at_full = True

        for t in range(rollout_steps):
            obs_t = torch.from_numpy(obs).float()
            priv_t = torch.from_numpy(priv).float()
            obs_buf[t] = obs_t
            priv_buf[t] = priv_t

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_t, priv_t)

            act_buf[t] = action
            logp_buf[t] = logprob
            val_buf[t] = value

            act_np = np.clip(action.numpy(), -1.0, 1.0)
            next_obs = np.zeros_like(obs)
            next_priv = np.zeros_like(priv)
            final_obs_step = np.zeros_like(obs)
            final_priv_step = np.zeros_like(priv)
            rewards = np.zeros(n_envs, dtype=np.float32)
            terms = np.zeros(n_envs, dtype=np.float32)
            dones = np.zeros(n_envs, dtype=np.float32)

            for i, env in enumerate(envs):
                no, rew, term, trunc, info = env.step(act_np[i])
                ep_returns[i] += rew
                ep_lengths[i] += 1
                done = term or trunc
                rewards[i] = rew
                terms[i] = 1.0 if term else 0.0
                dones[i] = 1.0 if done else 0.0
                final_obs_step[i] = no
                final_priv_step[i] = info["privileged_obs"]
                if done:
                    s_idx = int(getattr(env, "last_spawn_idx", 0)) % len(fail_emas[i])
                    fail_emas[i][s_idx] = 0.85 * fail_emas[i][s_idx] + 0.15 * (1.0 if term else 0.0)
                    if term:
                        sp_list = COURSE_TRAIN_SPAWNS[courses[i]]
                        cur_wp = int(env._wp_idx)
                        prev_sps = [(j, abs(int(sp[2]) - cur_wp)) for j, sp in enumerate(sp_list) if int(sp[2]) <= cur_wp]
                        if prev_sps:
                            fail_idx = min(prev_sps, key=lambda kv: kv[1])[0]
                            fail_emas[i][fail_idx] = 0.80 * fail_emas[i][fail_idx] + 0.20
                    if trunc or (not term and env.progress_m >= 2.8):
                        env_scales[i] = min(1.00, env_scales[i] + 0.08)
                    elif ep_lengths[i] < 180 and (term or env.progress_m < 1.2):
                        env_scales[i] = max(min_floor, env_scales[i] - 0.04)
                    env_scales[i] = max(min_floor, min(1.00, env_scales[i]))
                    completed_returns.append(float(ep_returns[i]))
                    completed_lengths.append(int(ep_lengths[i]))
                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0
                    env.set_curriculum_scale(env_scales[i])
                    rst_opts = None
                    if resuming or (env_scales[i] >= 0.99 and update_frac >= 0.25):
                        if np.random.rand() < 0.40:
                            rst_opts = {"spawn_idx": 0}
                        else:
                            weights = 0.35 + 0.65 * fail_emas[i]
                            probs = weights / float(np.sum(weights))
                            chosen = int(np.random.choice(len(fail_emas[i]), p=probs))
                            rst_opts = {"spawn_idx": chosen}
                    no, inf = env.reset(options=rst_opts)
                    next_obs[i] = no
                    next_priv[i] = inf["privileged_obs"]
                else:
                    next_obs[i] = no
                    next_priv[i] = info["privileged_obs"]

            rew_buf[t] = torch.from_numpy(rewards)
            term_buf[t] = torch.from_numpy(terms)
            done_buf[t] = torch.from_numpy(dones)
            next_obs_buf[t] = torch.from_numpy(final_obs_step).float()
            final_obs_buf[t] = torch.from_numpy(final_obs_step).float()
            final_priv_buf[t] = torch.from_numpy(final_priv_step).float()
            obs, priv = next_obs, next_priv

        with torch.no_grad():
            next_val = agent.get_value(torch.from_numpy(priv).float(), torch.from_numpy(obs).float())
            final_val_buf = torch.zeros_like(rew_buf)
            done_mask = done_buf > 0.5
            if bool(done_mask.any()):
                final_val_buf[done_mask] = agent.get_value(
                    final_priv_buf[done_mask], final_obs_buf[done_mask]
                )
            adv_buf, ret_buf = compute_gae_with_truncation(
                rew_buf=rew_buf,
                val_buf=val_buf,
                term_buf=term_buf,
                done_buf=done_buf,
                next_val=next_val,
                final_val_buf=final_val_buf,
                gamma=gamma,
                gae_lambda=gae_lambda,
            )

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_next_obs = next_obs_buf.reshape(-1, obs_dim)
        b_not_done = (1.0 - done_buf).reshape(-1)
        b_priv = priv_buf.reshape(-1, priv_dim)
        b_act = act_buf.reshape(-1, action_dim)
        b_logp = logp_buf.reshape(-1)
        b_val = val_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)

        inds = np.arange(batch_size)
        mb_size = 512
        last_kl = 0.0
        for _ in range(5):
            np.random.shuffle(inds)
            for start in range(0, batch_size, mb_size):
                mb = inds[start : start + mb_size]
                _, new_logp, ent, new_val = agent.get_action_and_value(b_obs[mb], b_priv[mb], b_act[mb])
                mean_cur = agent.actor_mean(agent.normalize_obs(b_obs[mb]))
                mean_nxt = agent.actor_mean(agent.normalize_obs(b_next_obs[mb]))
                in_drop_or_roll = (
                    (b_obs[mb, 1].abs() > 0.22)
                    | (b_obs[mb, 5] < -0.50)
                    | (b_obs[mb, 55:76].min(dim=-1).values < -0.35)
                )
                w_caps = torch.where(in_drop_or_roll, 0.02, 1.0) * b_not_done[mb]
                caps_loss = ((((mean_nxt - mean_cur) ** 2).sum(dim=-1)) * w_caps).mean()
                logratio = new_logp - b_logp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    last_kl = float(((ratio - 1.0) - logratio).mean().item())
                mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss_unclipped = (new_val - b_ret[mb]) ** 2
                v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -clip_coef, clip_coef)
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent.mean() + 0.10 * caps_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # Freeze obs_rms during rollout+PPO updates so epoch-0 likelihood ratio strictly equals 1.0, then refresh once
        agent.update_obs_rms(b_obs.numpy(), b_priv.numpy())

        if update % 16 == 0 or update == num_updates:
            recent_r = float(np.mean(completed_returns[-32:])) if completed_returns else 0.0
            recent_l = float(np.mean(completed_lengths[-32:])) if completed_lengths else 0.0
            sps = int((update * batch_size) / max(1e-3, time.perf_counter() - t_start))
            eval_str = ""
            run_lap_eval = (update % 32 == 0 or update == num_updates) and (resuming or float(np.mean(env_scales)) >= 0.95)
            stop_early = False
            if run_lap_eval or update % 24 == 0:
                sc_score = _quick_parkour_eval_score(agent, blind_mode=blind_mode)
                ev_score = 0.05 * sc_score
                if run_lap_eval:
                    print(f"  [MID-RUN FULL-LAP CHECK @ step {update*batch_size}]", flush=True)
                    lap_res, min_fin, mean_fin = evaluate_full_laps(agent, blind_mode=blind_mode, n_episodes=8)
                    mean_da = float(np.mean([float(lap_res[c]["mean_action_rate"]) for c in ALL_COURSES]))
                    ev_score = 150.0 * min_fin + 80.0 * mean_fin + 0.05 * sc_score - 45.0 * max(0.0, mean_da - 0.30)
                    eval_str = f" | lap_min={min_fin*100:.0f}% lap_avg={mean_fin*100:.0f}% da={mean_da:.2f} sc={sc_score:.1f}"
                    if min_fin >= 0.80:
                        print(f"  [20-SEED VERIFICATION @ step {update*batch_size}]", flush=True)
                        lap_res20, min_fin20, mean_fin20 = evaluate_full_laps(agent, blind_mode=blind_mode, n_episodes=20)
                        mean_da20 = float(np.mean([float(lap_res20[c]["mean_action_rate"]) for c in ALL_COURSES]))
                        ev_score = 150.0 * min_fin20 + 80.0 * mean_fin20 + 0.05 * sc_score - 45.0 * max(0.0, mean_da20 - 0.30)
                        eval_str = f" | lap20_min={min_fin20*100:.0f}% lap20_avg={mean_fin20*100:.0f}% da={mean_da20:.2f} sc={sc_score:.1f}"
                        if min_fin20 >= 0.80 and (blind_mode or mean_da20 <= 0.45):
                            stop_early = True
                else:
                    eval_str = f" | parkour_sc={sc_score:5.1f}"
                can_save = run_lap_eval or not (resuming or float(np.mean(env_scales)) >= 0.95)
                if stop_early or (can_save and ev_score > best_eval_score) or not os.path.exists(save_path):
                    best_eval_score = max(best_eval_score, ev_score)
                    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                    torch.save(
                        {
                            "state_dict": agent.state_dict(),
                            "obs_dim": obs_dim,
                            "priv_dim": priv_dim,
                            "action_dim": action_dim,
                            "hidden_dim": 224,
                            "privileged_critic": privileged_critic,
                            "blind_mode": blind_mode,
                            "domain_randomization": domain_randomization,
                            "train_steps": prior_steps + update * batch_size,
                            "eval_score": round(ev_score, 3),
                        },
                        save_path,
                    )
                    eval_str += " [SAVED BEST]"
            print(
                f"[{label}] step={update*batch_size:7d}/{total_steps} | "
                f"scale={np.mean(env_scales):.2f} | ep_ret={recent_r:6.1f} | ep_len={recent_l:5.1f} | kl={last_kl:.4f} | {sps} steps/s{eval_str}",
                flush=True,
            )
            if stop_early:
                print(f"[{label}] Early exit: achieved >=80% full laps on all 4 courses across 20 seeds!", flush=True)
                break

    for env in envs:
        env.close()
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()
    return agent


def _bootstrap_ci(values: List[float], seed: int = 0, n_boot: int = 1000) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1 or float(np.std(arr)) == 0.0:
        m = round(float(np.mean(arr)), 4)
        return [m, m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def evaluate_policy(
    policy_name: str,
    agent: Optional[AsymmetricQuadrupedActorCritic] = None,
    blind_mode: bool = False,
    n_episodes: int = 20,
    seed_offset: int = 2000,
) -> Dict[str, Dict[str, object]]:
    """Evaluate a controller across 6 hard Void & Vertical Parkour scenarios (20 seeds each at full 1.0x scale)."""
    scenarios = {
        "void_chasms": {
            "course": "void_parkour", "spawn_xy": (0.85, 0.00), "spawn_yaw": 0.0, "wp_idx": 0,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 420,
        },
        "staggered_vertical_4step": {
            "course": "void_parkour", "spawn_xy": (4.70, 0.00), "spawn_yaw": 0.0, "wp_idx": 3,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 550,
        },
        "tower_5step_80cm": {
            "course": "staggered_tower", "spawn_xy": (0.65, 0.00), "spawn_yaw": 0.0, "wp_idx": 0,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 780,
        },
        "sheer_drop_1m": {
            "course": "staggered_tower", "spawn_xy": (7.10, 0.00), "spawn_yaw": 0.0, "wp_idx": 8,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 300,
        },
        "stepping_stones_void": {
            "course": "staggered_tower", "spawn_xy": (9.80, 0.00), "spawn_yaw": 0.0, "wp_idx": 9,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 360,
        },
        "vertical_wall_32cm": {
            "course": "hurdle_tunnel", "spawn_xy": (2.65, 0.00), "spawn_yaw": 0.0, "wp_idx": 1,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 360,
        },
        "tunnel_crouch_3m": {
            "course": "hurdle_tunnel", "spawn_xy": (5.20, 0.00), "spawn_yaw": 0.0, "wp_idx": 2,
            "friction": 1.05, "payload": 0.0, "kp_scale": 1.0, "kick": None, "max_steps": 320,
        },
    }
    results: Dict[str, Dict[str, object]] = {}

    for sc_name, cfg in scenarios.items():
        max_steps = int(cfg["max_steps"])
        env = MuJoCoQuadrupedEnv(
            course=cfg["course"],
            blind_mode=blind_mode,
            domain_randomization=False,
            random_pushes=False,
            terminate_off_track=False,
            terminate_on_stall=True,
            max_steps=max_steps,
        )
        env.set_curriculum_scale(1.0)
        survivals, void_deaths, stalls, clears, progs, peak_zs, roof_hits_list, wall_hits_list, returns, lengths, vxs, rates, jerks, taus = [], [], [], [], [], [], [], [], [], [], [], [], [], []

        for ep in range(n_episodes):
            ep_seed = int(seed_offset) + ep
            if agent is not None and hasattr(agent, "reset"):
                agent.reset(seed=ep_seed)
            obs, _ = env.reset(
                seed=ep_seed,
                options={
                    "nominal": True,
                    "friction": cfg["friction"],
                    "payload": cfg["payload"],
                    "kp_scale": cfg["kp_scale"],
                    "spawn_xy": cfg["spawn_xy"],
                    "spawn_yaw": cfg["spawn_yaw"],
                    "wp_idx": cfg["wp_idx"],
                },
            )
            if agent is None:
                env.set_command(0.65, 0.0, 0.0, target_height=0.305, manual=True)
            ep_rew = 0.0
            fell = False
            died_void = False
            stalled = False
            peak_z = 0.0
            max_x = float(cfg["spawn_xy"][0])
            roof_hits = 0
            wall_hits = 0
            steps = 0
            settled_steps = 0
            ep_vxs, ep_rates, ep_jerks, ep_taus = [], [], [], []
            for s in range(max_steps):
                if cfg["kick"] is not None and s in (60, 150):
                    sign = 1.0 if s == 60 else -1.0
                    env.apply_external_kick((cfg["kick"][0], sign * cfg["kick"][1]), duration_steps=8)
                if agent is None:
                    action = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    with torch.no_grad():
                        action = agent.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy()
                obs, r, term, trunc, info = env.step(action)
                ep_rew += r
                ep_vxs.append(float(info["linvel_body"][0]))
                ep_rates.append(float(info.get("action_rate", 0.0)))
                ep_jerks.append(float(info.get("action_jerk", 0.0)))
                ep_taus.append(float(info.get("torque_rms", 0.0)))
                peak_z = max(peak_z, float(info["trunk_height"]))
                px_now = float(info["trunk_pos"][0])
                max_x = max(max_x, px_now)
                if info.get("roof_hit"):
                    roof_hits += 1
                if info.get("wall_hit"):
                    wall_hits += 1
                steps += 1
                if term:
                    fell = bool(info.get("fallen", False))
                    died_void = bool(info.get("died_in_void", False))
                    stalled = bool(info.get("stalled", False))
                    break
                settled_ok = abs(float(info["gravity_body"][2])) > 0.70
                if sc_name == "void_chasms" and px_now > 3.60 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "staggered_vertical_4step" and peak_z >= 0.58 and px_now > 8.50 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "tower_5step_80cm" and peak_z >= 1.22 and px_now > 8.80 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "sheer_drop_1m" and px_now > 9.25 and float(info["trunk_height"]) < 0.55 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "stepping_stones_void" and px_now > 11.40 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "vertical_wall_32cm" and peak_z >= 0.46 and px_now > 4.95 and settled_ok:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                elif sc_name == "tunnel_crouch_3m" and max_x > 9.45:
                    break
                else:
                    settled_steps = 0
                if trunc:
                    break

            end_x = float(env.data.qpos[0])
            prog = float(env.progress_m)
            surv = 0.0 if (fell or died_void or stalled) else 1.0
            if sc_name == "void_chasms":
                clr = 1.0 if (not fell and not died_void and not stalled and end_x > 3.60) else 0.0
            elif sc_name == "staggered_vertical_4step":
                clr = 1.0 if (not fell and not died_void and not stalled and peak_z >= 0.58 and end_x > 8.50) else 0.0
            elif sc_name == "tower_5step_80cm":
                clr = 1.0 if (not fell and not died_void and not stalled and peak_z >= 1.22 and end_x > 8.80) else 0.0
            elif sc_name == "sheer_drop_1m":
                clr = 1.0 if (not fell and not died_void and not stalled and float(env.data.qpos[2]) < 0.55 and end_x > 9.25) else 0.0
            elif sc_name == "stepping_stones_void":
                clr = 1.0 if (not fell and not died_void and not stalled and end_x > 11.40) else 0.0
            elif sc_name == "vertical_wall_32cm":
                clr = 1.0 if (not fell and not died_void and not stalled and peak_z >= 0.46 and end_x > 4.95) else 0.0
            else:
                clr = 1.0 if (not fell and not died_void and not stalled and max_x > 9.45 and roof_hits == 0) else 0.0

            survivals.append(surv)
            void_deaths.append(1.0 if died_void else 0.0)
            stalls.append(1.0 if stalled else 0.0)
            clears.append(clr)
            progs.append(prog)
            peak_zs.append(peak_z)
            roof_hits_list.append(float(roof_hits))
            wall_hits_list.append(float(wall_hits))
            returns.append(float(ep_rew))
            lengths.append(steps)
            vxs.append(float(np.mean(ep_vxs)) if ep_vxs else 0.0)
            rates.append(float(np.mean(ep_rates)) if ep_rates else 0.0)
            jerks.append(float(np.mean(ep_jerks)) if ep_jerks else 0.0)
            taus.append(float(np.mean(ep_taus)) if ep_taus else 0.0)
        env.close()

        sc_out: Dict[str, object] = {
            "n_episodes": n_episodes,
            "survival_rate": round(float(np.mean(survivals)), 4),
            "survival_ci95": _bootstrap_ci(survivals, seed=11),
            "void_death_rate": round(float(np.mean(void_deaths)), 4),
            "stall_rate": round(float(np.mean(stalls)), 4),
            "clear_rate": round(float(np.mean(clears)), 4),
            "clear_ci95": _bootstrap_ci(clears, seed=22),
            "mean_progress_m": round(float(np.mean(progs)), 3),
            "peak_z_m": round(float(np.mean(peak_zs)), 3),
            "mean_roof_hits": round(float(np.mean(roof_hits_list)), 2),
            "mean_wall_hits": round(float(np.mean(wall_hits_list)), 2),
            "mean_vx_mps": round(float(np.mean(vxs)), 3),
            "mean_action_rate": round(float(np.mean(rates)), 3),
            "mean_action_jerk": round(float(np.mean(jerks)), 3),
            "mean_torque_rms": round(float(np.mean(taus)), 2),
            "mean_return": round(float(np.mean(returns)), 2),
            "mean_steps": round(float(np.mean(lengths)), 1),
        }
        results[sc_name] = sc_out
        print(
            f"  [{policy_name:22s}] {sc_name:24s}: surv={sc_out['survival_rate']:.2f} "
            f"void={sc_out['void_death_rate']:.2f} stall={sc_out['stall_rate']:.2f} clr={sc_out['clear_rate']:.2f} "
            f"vx={sc_out['mean_vx_mps']:4.2f} da={sc_out['mean_action_rate']:4.2f} peak_z={sc_out['peak_z_m']:.3f}m roof={sc_out['mean_roof_hits']:4.1f}",
            flush=True,
        )
    return results


def _load_ckpt(path: str, default_priv: bool) -> AsymmetricQuadrupedActorCritic:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    agent = AsymmetricQuadrupedActorCritic(
        obs_dim=ckpt.get("obs_dim", 91),
        priv_dim=ckpt.get("priv_dim", 100),
        action_dim=ckpt.get("action_dim", 17),
        hidden_dim=ckpt.get("hidden_dim", 224),
        privileged_critic=ckpt.get("privileged_critic", default_priv),
    )
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()
    return agent


def main():
    parser = argparse.ArgumentParser(description="Train & Evaluate Perceptive Parkour PPO vs Blind PPO")
    parser.add_argument("--steps", type=int, default=3_200_000, help="Equal training steps for Perceptive & Blind PPO")
    parser.add_argument("--ablation-steps", type=int, default=None, help="Optional override for Blind PPO steps")
    parser.add_argument("--episodes", type=int, default=20, help="Deterministic evaluation seeds per scenario/course")
    parser.add_argument("--resume", action="store_true", help="Resume from existing best/blind checkpoints at 1.0x scale")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing checkpoints without retraining")
    parser.add_argument("--perceptive-only", action="store_true", help="Train Perceptive PPO only (skip Blind PPO during tuning)")
    parser.add_argument("--eval-laps", action="store_true", help="Run full-lap 4-course evaluation & save report")
    parser.add_argument("--course-weights", type=str, default=None, help="Comma-separated weights for void_parkour,staggered_tower,full_gauntlet,hurdle_tunnel")
    args = parser.parse_args()
    ablation_steps = args.ablation_steps if args.ablation_steps is not None else args.steps
    c_weights = [int(x) for x in args.course_weights.split(",")] if args.course_weights else None

    best_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_best.pt")
    blind_pt = os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_blind.pt")
    onnx_path = os.path.join(PROJECT_ROOT, "outputs", "quadruped_policy.onnx")
    eval_json = os.path.join(PROJECT_ROOT, "outputs", "quadruped_parkour_eval.json")
    compat_eval_json = os.path.join(PROJECT_ROOT, "outputs", "quadruped_push_recovery_eval.json")

    if args.eval_only and os.path.exists(best_pt):
        perceptive_agent = _load_ckpt(best_pt, True)
        blind_agent = _load_ckpt(blind_pt, False) if (not args.perceptive_only and os.path.exists(blind_pt)) else None
    else:
        print("=== 1. Training End-to-End Perceptive Parkour PPO (36 Rays + Privileged Critic + DR) ===", flush=True)
        perceptive_agent = train_ppo(
            total_steps=args.steps,
            blind_mode=False,
            domain_randomization=True,
            random_pushes=True,
            privileged_critic=True,
            seed=42,
            save_path=best_pt,
            resume_path=best_pt if args.resume else None,
            course_weights=c_weights,
        )
        if not args.perceptive_only:
            print("\n=== 2. Training Blind Proprioceptive PPO Ablation (Zeroed Rays + DR) ===", flush=True)
            blind_agent = train_ppo(
                total_steps=ablation_steps,
                blind_mode=True,
                domain_randomization=True,
                random_pushes=True,
                privileged_critic=False,
                seed=42,
                save_path=blind_pt,
                resume_path=blind_pt if args.resume else None,
            )
        else:
            blind_agent = _load_ckpt(blind_pt, False) if os.path.exists(blind_pt) and torch.load(blind_pt, map_location="cpu", weights_only=False).get("obs_dim") == 91 else None

    try:
        export_quadruped_onnx(perceptive_agent, onnx_path)
        print(f"Exported self-contained ONNX policy -> {onnx_path}", flush=True)
    except ImportError as exc:
        print(f"Skipping ONNX export ({exc})", flush=True)

    tot_p = int(torch.load(best_pt, map_location="cpu", weights_only=False).get("train_steps", args.steps)) if os.path.exists(best_pt) else args.steps
    tot_b = int(torch.load(blind_pt, map_location="cpu", weights_only=False).get("train_steps", ablation_steps)) if os.path.exists(blind_pt) else 0

    print(f"\n=== 3. Held-Out Full-Lap {args.episodes}-Seed Evaluation Across All 4 Courses (seeds 2000..{2000 + args.episodes - 1}) ===", flush=True)
    laps_p, p_min, p_avg = evaluate_full_laps(perceptive_agent, blind_mode=False, n_episodes=args.episodes, seed_offset=2000)
    laps_b, b_min, b_avg = (evaluate_full_laps(blind_agent, blind_mode=True, n_episodes=args.episodes, seed_offset=2000) if blind_agent is not None else ({}, 0.0, 0.0))
    laps_cpg, _, _ = evaluate_full_laps(None, blind_mode=True, n_episodes=args.episodes, seed_offset=2000)
    print(f"SUMMARY FULL LAPS -> Perceptive: min={p_min*100:.1f}% avg={p_avg*100:.1f}% | Blind: min={b_min*100:.1f}% avg={b_avg*100:.1f}%", flush=True)

    if args.perceptive_only and not args.eval_laps:
        return

    print(f"\n=== 4. Held-Out {args.episodes}-Seed Evaluation Across 7 Hard Parkour Scenarios ===", flush=True)
    report = {
        "metadata": {
            "n_episodes_per_scenario": args.episodes,
            "held_out_seed_offset": 2000,
            "perceptive_train_steps": tot_p,
            "blind_train_steps": tot_b,
            "obs_dim": 91,
            "action_dim": 17,
            "courses": list(ALL_COURSES),
        },
        "full_lap_eval": {
            "open_loop_cpg_prior": laps_cpg,
            "blind_proprioceptive_ppo": laps_b,
            "perceptive_parkour_ppo": laps_p,
        },
        "open_loop_cpg_prior": evaluate_policy("Open-Loop CPG", None, blind_mode=True, n_episodes=args.episodes, seed_offset=2000),
        "blind_proprioceptive_ppo": evaluate_policy("Blind PPO (No Rays)", blind_agent, blind_mode=True, n_episodes=args.episodes, seed_offset=2000) if blind_agent is not None else {},
        "perceptive_parkour_ppo": evaluate_policy("Perceptive Parkour PPO", perceptive_agent, blind_mode=False, n_episodes=args.episodes, seed_offset=2000),
    }
    for out_p in (eval_json, compat_eval_json):
        with open(out_p, "w") as f:
            json.dump(report, f, indent=2)
    print(f"\nSaved genuine benchmark report -> {eval_json}", flush=True)


if __name__ == "__main__":
    main()

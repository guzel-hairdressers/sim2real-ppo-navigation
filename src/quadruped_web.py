"""Interactive 3D MuJoCo Quadruped simulation manager & HTML UI for Perceptive Parkour RL."""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from envs.mujoco_quadruped_env import (
    COURSE_FILES,
    COURSE_LABELS,
    COURSE_ZONES,
    MuJoCoQuadrupedEnv,
)
from src.quadruped_actor_critic import AsymmetricQuadrupedActorCritic
from src.quadruped_diffusion import QuadrupedDiffusionController

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

COURSE_ZONE_LABELS: Dict[str, Dict[str, str]] = {
    "void_parkour": {
        "voids": "1. Abyss Void Chasms (0.20-0.22m)",
        "stairs_wall": "2. Staggered 13.5->54cm + Void Climb",
        "cliff_leap": "3. 54cm Sheer Cliff Drop",
        "ret_wall": "4. Return 34cm Vertical Wall",
        "tunnel": "5. 2.4m Crouch Tunnel & Void",
    },
    "staggered_tower": {
        "tower": "1. 7-Step Tower (14.5->100cm)",
        "summit": "2. Mid-Tower Void -> 100cm Summit",
        "sheer_drop": "3. Sheer 1.00m Cliff Drop",
        "stones": "4. Abyss Stepping Stones (0.20m)",
        "ret_pyramid": "5. Return Staggered Pyramid",
        "ret_voids": "6. Return Voids -> West Deck",
    },
    "full_gauntlet": {
        "stairs": "1. Stairs -> 40.5cm Sheer Drop",
        "hurdles": "2. 14cm Box & 34cm Vertical Wall",
        "chicane": "3. S-Wall Chicane",
        "tunnel": "4. 3.2m Crouch Tunnel (0.275m)",
        "ice_rubble": "5. Rubble & Ice (mu=0.38)",
    },
    "hurdle_tunnel": {
        "hurdles": "1. 14cm Box & 34cm Vertical Wall",
        "wall34": "2. 34cm Vertical Wall Approach",
        "tunnel": "3. 3.2m Long Crouch Tunnel",
        "ret_tunnel": "4. Return 2.6m Tunnel",
        "gate": "5. 1.8m Low Gate (0.275m)",
    },
}


class QuadrupedWebManager:
    """Runs real-time 50 Hz MuJoCo End-to-End Perceptive Parkour RL + 25 FPS 3D rendering."""

    def __init__(self, initial_course: str = "void_parkour"):
        self.course: str = initial_course if initial_course in COURSE_FILES else "void_parkour"
        self.dr_agent = self._load_agent(os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_best.pt"), True)
        self.diffusion_agent = self._load_diffusion_agent(os.path.join(PROJECT_ROOT, "outputs", "quadruped_diffusion_best.pt"))
        self.blind_agent = self._load_agent(os.path.join(PROJECT_ROOT, "outputs", "quadruped_ppo_blind.pt"), False)
        self.policy_mode = "dr_ppo"  # "dr_ppo" | "diffusion" | "blind_ppo" | "cpg_only"
        self.falls_by_policy: Dict[str, int] = {"dr_ppo": 0, "diffusion": 0, "blind_ppo": 0, "cpg_only": 0}
        self.void_deaths_by_policy: Dict[str, int] = {"dr_ppo": 0, "diffusion": 0, "blind_ppo": 0, "cpg_only": 0}
        self.stalls_by_policy: Dict[str, int] = {"dr_ppo": 0, "diffusion": 0, "blind_ppo": 0, "cpg_only": 0}
        self.wipeout_hold_steps: int = 0
        self._void_hold_mode: bool = False
        self._stall_hold_mode: bool = False
        self._watchdog_ref_pos = np.zeros(2, dtype=np.float32)
        self._watchdog_steps: int = 0
        self._policy_labels = {
            "dr_ppo": "Perceptive Parkour PPO (CAPS)",
            "diffusion": "Perceptive Diffusion (1D-CNN DDIM)",
            "blind_ppo": "Blind PPO (Zeroed Rays)",
            "cpg_only": "Open-Loop CPG Prior (No RL)",
        }

        self.lock = threading.Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.last_info: Dict[str, Any] = {}
        self.is_running = False
        self.last_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._reset_requested = False

        # Autonomous RL mode: zero hardcoded obstacle rules (manual_override=False)
        self.auto_nav: bool = True
        self.lidar_min_m: float = 3.5
        self.overhead_min_m: float = 2.0

        self.env = self._make_env(self.course, blind_mode=False)
        self._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0)

    def _make_env(self, course: str, blind_mode: bool) -> MuJoCoQuadrupedEnv:
        return MuJoCoQuadrupedEnv(
            course=course,
            blind_mode=blind_mode,
            domain_randomization=False,
            random_pushes=False,
            terminate_off_track=False,
            max_steps=100000,
            render_width=640,
            render_height=480,
        )

    @staticmethod
    def _load_agent(path: str, default_priv: bool) -> Optional[AsymmetricQuadrupedActorCritic]:
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if int(ckpt.get("obs_dim", 91)) != 91 or int(ckpt.get("hidden_dim", 224)) != 224:
            return None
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

    @staticmethod
    def _load_diffusion_agent(path: str) -> Optional[QuadrupedDiffusionController]:
        if not os.path.exists(path):
            return None
        return QuadrupedDiffusionController.from_checkpoint(path)

    def _sync_mode_flags_locked(self) -> None:
        self.env.blind_mode = self.policy_mode == "blind_ppo"
        self.env.active_policy_label = self._policy_labels.get(self.policy_mode, self.policy_mode)
        if not self.auto_nav:
            self.env.manual_override = True
            self.env.nav_mode_label = "Manual Teleop"
        elif self.policy_mode == "cpg_only":
            self.env.manual_override = True
            self.env.set_command(0.65, 0.0, 0.0, target_height=0.305, manual=True)
            self.env.nav_mode_label = "Open-Loop CPG"
        elif self.policy_mode == "diffusion":
            self.env.manual_override = False
            self.env.nav_mode_label = "End-to-End 1D-CNN Diffusion"
        else:
            self.env.manual_override = False
            self.env.nav_mode_label = "End-to-End Blind RL" if self.env.blind_mode else "End-to-End Perceptive RL"

    def _reset_env_locked(
        self,
        spawn_xy: Optional[tuple] = (0.10, 0.00),
        spawn_yaw: Optional[float] = 0.0,
        wp_idx: int = 0,
        friction: Optional[float] = None,
        payload: Optional[float] = None,
    ) -> None:
        mu = self.env.current_friction if friction is None else friction
        dm = self.env.current_payload if payload is None else payload
        self.wipeout_hold_steps = 0
        self._void_hold_mode = False
        self._stall_hold_mode = False
        self.env.wiped_out = False
        self.env.died_in_void = False
        self.env.stalled = False
        opts: Dict[str, Any] = {
            "nominal": True,
            "friction": mu,
            "payload": dm,
            "wp_idx": wp_idx,
            "manual": (not self.auto_nav) or (self.policy_mode == "cpg_only"),
        }
        if spawn_xy is not None:
            opts["spawn_xy"] = spawn_xy
        if spawn_yaw is not None:
            opts["spawn_yaw"] = spawn_yaw
        reset_sd = getattr(self, "_reset_seed", 200)
        if self.diffusion_agent is not None:
            self.diffusion_agent.reset(seed=reset_sd)
        self.obs, self.last_info = self.env.reset(seed=reset_sd, options=opts)
        self._reset_seed = reset_sd + 1
        self._watchdog_ref_pos = self.env.data.qpos[0:2].astype(np.float32).copy()
        self._watchdog_steps = 0
        self._sync_mode_flags_locked()
        _, ranges = self.env.scan_lidar()
        self.lidar_min_m = float(np.min(ranges))
        self.overhead_min_m = float(self.env.last_overhead_min)

    def _set_course_locked(self, course: str) -> None:
        if course not in COURSE_FILES or course == self.course:
            return
        cam = self.env.camera_mode
        mu = self.env.current_friction
        dm = self.env.current_payload
        self.env.close()
        self.course = course
        self.env = self._make_env(course, blind_mode=(self.policy_mode == "blind_ppo"))
        self.env.camera_mode = cam
        self._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0, friction=mu, payload=dm)

    def _teleport_zone_locked(self, zone: str) -> None:
        zone_map = COURSE_ZONES.get(self.course, {})
        if zone not in zone_map:
            return
        sxy, syaw, wp_idx = zone_map[zone]
        self._reset_env_locked(spawn_xy=sxy, spawn_yaw=syaw, wp_idx=wp_idx)

    def teleport_zone(self, zone: str) -> None:
        with self.lock:
            self._teleport_zone_locked(zone)

    def ensure_started(self) -> None:
        with self.lock:
            if self.is_running and self._thread is not None and self._thread.is_alive():
                return
            self.is_running = True
            self._thread = threading.Thread(target=self._run_loop, name="mujoco-quadruped", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.is_running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.env.close()

    def set_controls(
        self,
        vx: Optional[float] = None,
        vy: Optional[float] = None,
        yaw_rate: Optional[float] = None,
        target_height: Optional[float] = None,
        friction: Optional[float] = None,
        payload: Optional[float] = None,
        policy: Optional[str] = None,
        camera_mode: Optional[str] = None,
        stress_test: Optional[bool] = None,
        auto_nav: Optional[bool] = None,
        course: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> None:
        alias = {
            "dr_ppo": "dr_ppo",
            "perceptive_ppo": "dr_ppo",
            "diffusion": "diffusion",
            "diffusion_policy": "diffusion",
            "diff": "diffusion",
            "blind_ppo": "blind_ppo",
            "no_dr_ppo": "blind_ppo",
            "no_dr": "blind_ppo",
            "cpg_only": "cpg_only",
            "cpg": "cpg_only",
        }
        with self.lock:
            if course is not None:
                self._set_course_locked(course)
            if zone is not None:
                self._teleport_zone_locked(zone)

            manual_vel = (vx is not None or vy is not None or yaw_rate is not None or target_height is not None)
            if auto_nav is not None:
                self.auto_nav = bool(auto_nav)
            elif manual_vel and not stress_test and zone is None and course is None:
                self.auto_nav = False

            if policy in alias:
                self.policy_mode = alias[policy]
                # Recompute obs immediately under new blind_mode flag & reset RHC diffusion buffer
                self.env.blind_mode = self.policy_mode == "blind_ppo"
                if self.diffusion_agent is not None:
                    self.diffusion_agent.reset(seed=getattr(self, "_reset_seed", 200))
                self.obs = self.env._get_obs()

            self._sync_mode_flags_locked()

            if not self.auto_nav or manual_vel:
                cmd = self.env.command.copy()
                self.env.set_command(
                    float(cmd[0] if vx is None else vx),
                    float(cmd[1] if vy is None else vy),
                    float(cmd[2] if yaw_rate is None else yaw_rate),
                    target_height=target_height,
                    manual=not self.auto_nav,
                )
            if friction is not None or payload is not None:
                self.env.set_physics_params(friction=friction, payload_mass=payload)
            if camera_mode in ("chase", "side", "overhead"):
                self.env.camera_mode = camera_mode
            if stress_test:
                self.env.set_physics_params(friction=0.25, payload_mass=2.0)
                self.env.kp_scale = np.full(12, 0.78, dtype=np.float32)
                self.env.apply_external_kick((0.0, 80.0), duration_steps=8)

    def kick(self, force_x: float = 0.0, force_y: float = 65.0, duration_steps: int = 8) -> None:
        with self.lock:
            self.env.apply_external_kick((force_x, force_y), duration_steps=max(1, min(20, int(duration_steps))))

    def request_reset(self) -> None:
        self._reset_requested = True

    def status_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            info = self.last_info
            cmd = self.env.command.tolist()
            linvel = info.get("linvel_body", np.zeros(3)).tolist()
            angvel = info.get("angvel_body", np.zeros(3)).tolist()
            kick = info.get("kick_force", np.zeros(3)).tolist()
            return {
                "ready": self.latest_jpeg is not None,
                "error": self.last_error,
                "course": self.course,
                "course_label": COURSE_LABELS.get(self.course, self.course),
                "zones": list(COURSE_ZONES.get(self.course, {}).keys()),
                "zone_labels": COURSE_ZONE_LABELS.get(self.course, {}),
                "policy_mode": self.policy_mode,
                "camera_mode": self.env.camera_mode,
                "auto_nav": bool(self.auto_nav),
                "nav_state": self.env.nav_state_label,
                "lidar_min_m": round(float(self.lidar_min_m), 2),
                "overhead_min_m": round(float(self.overhead_min_m), 2),
                "target_height": round(float(self.env.target_height), 3),
                "learned_lift": round(float(self.env.step_lift), 3),
                "progress_m": round(float(self.env.progress_m), 2),
                "command": {"vx": round(cmd[0], 2), "vy": round(cmd[1], 2), "yaw_rate": round(cmd[2], 2)},
                "actual_vel": {"vx": round(linvel[0], 2), "vy": round(linvel[1], 2), "yaw_rate": round(angvel[2], 2)},
                "trunk_height": round(float(info.get("trunk_height", 0.31)), 3),
                "friction": round(float(self.env.current_friction), 2),
                "payload_kg": round(float(self.env.current_payload), 2),
                "kick_force_n": round(float(np.hypot(kick[0], kick[1])), 1),
                "step": int(self.env.step_count),
                "sim_seconds": round(float(self.env.step_count * self.env.dt), 1),
                "action_rate": round(float(info.get("action_rate", 0.0)), 3),
                "action_jerk": round(float(info.get("action_jerk", 0.0)), 3),
                "fallen": bool(info.get("fallen", False)),
                "died_in_void": bool(self._void_hold_mode),
                "stalled": bool(self._stall_hold_mode),
                "wiped_out": bool(self.wipeout_hold_steps > 0),
                "falls": dict(self.falls_by_policy),
                "void_deaths": dict(self.void_deaths_by_policy),
                "stalls": dict(self.stalls_by_policy),
            }

    def _select_action(self, obs: np.ndarray) -> np.ndarray:
        if self.policy_mode == "diffusion" and self.diffusion_agent is not None:
            return np.asarray(self.diffusion_agent.act_deterministic(obs), dtype=np.float32)
        if self.policy_mode == "dr_ppo" and self.dr_agent is not None:
            with torch.no_grad():
                return self.dr_agent.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy()
        if self.policy_mode == "blind_ppo" and self.blind_agent is not None:
            with torch.no_grad():
                return self.blind_agent.act_deterministic(torch.from_numpy(obs).unsqueeze(0).float()).squeeze(0).numpy()
        return np.zeros(self.env.action_dim, dtype=np.float32)

    def _run_loop(self) -> None:
        step_idx = 0
        try:
            while self.is_running:
                t0 = time.perf_counter()
                with self.lock:
                    self._sync_mode_flags_locked()
                    if self._reset_requested:
                        self._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0)
                        self._reset_requested = False

                    if self.wipeout_hold_steps > 0:
                        self.wipeout_hold_steps -= 1
                        self.env.died_in_void = self._void_hold_mode
                        self.env.stalled = self._stall_hold_mode
                        self.env.wiped_out = (not self._stall_hold_mode) and (not self._void_hold_mode)
                        obs, _, _, _, info = self.env.step(np.zeros(self.env.action_dim, dtype=np.float32))
                        self.obs = obs
                        self.last_info = info
                        if self.wipeout_hold_steps == 0:
                            self._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0)
                    else:
                        action = self._select_action(self.obs)
                        obs, _, term, trunc, info = self.env.step(action)
                        self.obs = obs
                        self.last_info = info
                        self.overhead_min_m = float(self.env.last_overhead_min)
                        px_now, py_now = float(self.env.data.qpos[0]), float(self.env.data.qpos[1])
                        if self.auto_nav:
                            if float(np.hypot(px_now - float(self._watchdog_ref_pos[0]), py_now - float(self._watchdog_ref_pos[1]))) >= 0.18:
                                self._watchdog_ref_pos[:] = (px_now, py_now)
                                self._watchdog_steps = 0
                            else:
                                self._watchdog_steps += 1
                        else:
                            self._watchdog_ref_pos[:] = (px_now, py_now)
                            self._watchdog_steps = 0

                        if term:
                            if info.get("died_in_void"):
                                self.void_deaths_by_policy[self.policy_mode] = self.void_deaths_by_policy.get(self.policy_mode, 0) + 1
                                self._void_hold_mode = True
                                self._stall_hold_mode = False
                                self.wipeout_hold_steps = 28
                                self.env.died_in_void = True
                                self.env.wiped_out = False
                            else:
                                self.falls_by_policy[self.policy_mode] = self.falls_by_policy.get(self.policy_mode, 0) + 1
                                self._void_hold_mode = False
                                self._stall_hold_mode = False
                                self.wipeout_hold_steps = 28
                                self.env.wiped_out = True
                        elif self.auto_nav and self._watchdog_steps >= 200:
                            self.stalls_by_policy[self.policy_mode] = self.stalls_by_policy.get(self.policy_mode, 0) + 1
                            self._void_hold_mode = False
                            self._stall_hold_mode = True
                            self.wipeout_hold_steps = 22
                            self.env.stalled = True
                            self.env.nav_state_label = "STALLED - RESETTING"
                        elif trunc:
                            self._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0)

                    # Render 3D scene every 2 physics control steps (25 FPS video over 50 Hz physics)
                    if step_idx % 2 == 0 or self.latest_jpeg is None:
                        _, ranges = self.env.scan_lidar()
                        self.lidar_min_m = float(np.min(ranges))
                        frame = self.env.render()
                        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            self.latest_jpeg = buf.tobytes()
                step_idx += 1
                dt_used = time.perf_counter() - t0
                time.sleep(max(0.002, 0.02 - dt_used))
        except Exception as exc:
            self.last_error = str(exc)


QUADRUPED_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><title>MuJoCo 3D Quadruped // End-to-End Perceptive Parkour RL</title>
  <style>
  body { margin:0; background:#090d16; color:#f1f5f9; font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif; padding:18px; }
  .wrap { max-width:1240px; margin:0 auto; }
  nav { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:10px; margin-bottom:16px; }
  .tabs a { color:#94a3b8; text-decoration:none; padding:6px 12px; border-radius:6px; font-size:13px; border:1px solid transparent; }
  .tabs a.active { background:#0284c7; color:#fff; }
  .grid { display:grid; grid-template-columns:1.55fr 1fr; gap:16px; align-items:start; }
  .panel { background:#111827; border:1px solid #1f2937; border-radius:8px; padding:14px; }
  img { width:100%; border-radius:6px; background:#000; display:block; }
  label { display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1; margin-top:10px; }
  input[type=range] { width:100%; accent-color:#38bdf8; }
  .btn-row { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
  button { background:#1e293b; color:#f8fafc; border:1px solid #334155; padding:8px 11px; border-radius:6px; cursor:pointer; font-size:12px; font-weight:600; transition:background .15s, border-color .15s; }
  button:hover { border-color:#64748b; }
  button.primary { background:#0284c7; border-color:#38bdf8; color:#fff; }
  button.danger { background:#991b1b; border-color:#ef4444; }
  button.warn { background:#b45309; border-color:#f59e0b; color:#fff; width:100%; margin-top:12px; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:10px; }
  .stat { background:#0f172a; padding:8px; border-radius:6px; border:1px solid #1e293b; }
  .stat .k { font-size:10px; color:#94a3b8; text-transform:uppercase; }
  .stat .v { font-size:14px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }
  .explain { margin-top:12px; background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:10px 12px; font-size:12px; color:#cbd5e1; line-height:1.55; }
  .explain strong { color:#38bdf8; }
  code { color:#e2e8f0; background:#1e293b; padding:1px 4px; border-radius:3px; font-size:11px; }
</style>
</head>
<body>
<div class="wrap">
  <nav>
    <div><strong style="color:#38bdf8;">SIM2REAL PARKOUR RL LAB</strong> // MuJoCo 3.3 Dual-Stream Perceptive PPO (91D Obs &rarr; 17D PMTG Actions, 50Hz/200Hz)</div>
    <div class="tabs">
      <a href="/" class="active">3D MuJoCo Quadruped</a>
      <a href="/arena">2D Multi-Agent Tactics Arena</a>
    </div>
  </nav>
  <div class="grid">
    <div class="panel">
      <img src="/api/quadruped/stream" alt="MuJoCo 3D Quadruped Stream" />
      <div class="stats">
        <div class="stat"><div class="k">Actual vx / vy</div><div class="v" id="sVel">0.00 / 0.00 m/s</div></div>
        <div class="stat"><div class="k">Trunk z / Lift</div><div class="v" id="sZ">0.31 m</div></div>
        <div class="stat"><div class="k">Smoothness (da / dda)</div><div class="v" id="sSmooth">0.00 / 0.00</div></div>
      </div>
      <div class="stats" style="grid-template-columns:repeat(4,1fr);">
        <div class="stat"><div class="k">PPO Falls / Voids</div><div class="v" id="fDr" style="color:#34d399;">0 / 0</div></div>
        <div class="stat"><div class="k">Diffusion Falls / Voids</div><div class="v" id="fDiff" style="color:#a78bfa;">0 / 0</div></div>
        <div class="stat"><div class="k">Blind Falls / Voids</div><div class="v" id="fBlind" style="color:#fbbf24;">0 / 0</div></div>
        <div class="stat"><div class="k">CPG Falls / Voids</div><div class="v" id="fCpg" style="color:#f87171;">0 / 0</div></div>
      </div>
      <div class="explain">
        <strong>End-to-End Perceptive Parkour RL vs. 1D-CNN Trajectory Diffusion (Zero Hardcoded Rules):</strong> Dual-Stream encoders fuse <b>55D proprioception</b> and <b>36 real <code>mj_ray</code> sensors</b> (3&times;7 terrain/void grid separating solid <code>-1.00 m</code> sheer cliffs from <code>-2.00</code> open voids, 6 overhead probes, 9 horizontal LiDAR rays) to control <b>12 EMA-smoothed joint residuals + height, front/rear lift, yaw &amp; speed (up to 1.55 m/s)</b>.<br/>
        <strong>20-Seed Deterministic Sheer-Drop Benchmark (80 full laps + 140 scenario runs, <code>outputs/quadruped_parkour_eval.json</code>):</strong><br/>
        &bull; <b>Perceptive Parkour PPO (State-Adaptive CAPS, 12.81M)</b>: <b>68/80 (85.0% avg)</b> full laps (<b>80%</b> <code>void_parkour</code>, <b>70%</b> <code>1.0m staggered_tower</code>, <b>90%</b> <code>full_gauntlet</code>, <b>100%</b> <code>hurdle_tunnel</code>) &amp; <b>136/140 (97.1%)</b> scenarios (<b>0.90</b> <code>sheer_drop_1m</code>, <b>1.00</b> <code>0.275m</code> tunnel with <code>0.0</code> roof hits), mean <b>1.58 m/s</b>, <code>da=0.38</code>, <code>dda=0.33</code> (~3.8&times; lower jerk).<br/>
        &bull; <b>1D-CNN Diffusion Policy (4-step DDIM + DAgger, 2.18 ms/chunk)</b>: <b>56/80 (70.0% avg)</b> full laps (<b>70%</b>, <b>35%</b>, <b>85%</b>, <b>90%</b>) &amp; <b>132/140 (94.3%)</b> scenarios (<b>1.00</b> on <code>sheer_drop_1m</code> &amp; <code>0.275m</code> tunnel), lowest jerk (<code>da=0.35</code>, <b><code>dda=0.25</code></b>) at <b>1.55 m/s</b>.<br/>
        &bull; <b>Blind PPO (Zeroed Rays, Equal CAPS Env)</b>: <b>23.8% avg (0.0% min)</b> &mdash; <b>0.00</b> on <code>sheer_drop_1m</code> &amp; <code>1.0m</code> tower, <code>15/20</code> roof hits on <code>hurdle_tunnel</code> | <b>Open-Loop CPG</b>: <b>0.0%</b> laps.
      </div>
    </div>
    <div class="panel">
      <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;">1. Select Hard Obstacle Course</div>
      <div class="btn-row" id="courseBtns">
        <button id="btn_course_void_parkour" data-course="void_parkour" class="primary" onclick="setCourse('void_parkour')">1. Void Chasms &amp; 54cm Sheer Cliff</button>
        <button id="btn_course_staggered_tower" data-course="staggered_tower" onclick="setCourse('staggered_tower')">2. 1.0m Vertical Tower &amp; Sheer Drop</button>
        <button id="btn_course_full_gauntlet" data-course="full_gauntlet" onclick="setCourse('full_gauntlet')">3. Full 5-Zone Gauntlet (40.5cm Sheer)</button>
        <button id="btn_course_hurdle_tunnel" data-course="hurdle_tunnel" onclick="setCourse('hurdle_tunnel')">4. 34cm Vertical Wall &amp; 3.2m Tunnel</button>
      </div>
      <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-top:14px;">2. Select Controller (RL vs. Diffusion vs. Ablations)</div>
      <div class="btn-row" id="policyBtns">
        <button id="btn_dr_ppo" data-policy="dr_ppo" class="primary" onclick="setPolicy('dr_ppo')">Perceptive PPO (CAPS)</button>
        <button id="btn_diffusion" data-policy="diffusion" onclick="setPolicy('diffusion')">Perceptive Diffusion (1D-CNN)</button>
        <button id="btn_blind_ppo" data-policy="blind_ppo" onclick="setPolicy('blind_ppo')">Blind PPO (No Rays)</button>
        <button id="btn_cpg_only" data-policy="cpg_only" onclick="setPolicy('cpg_only')">Open-Loop CPG</button>
      </div>
      <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-top:14px;">3. Camera Perspective</div>
      <div class="btn-row" id="camBtns">
        <button id="btn_cam_chase" data-cam="chase" class="primary" onclick="setCam('chase')">Chase Cam</button>
        <button id="btn_cam_side" data-cam="side" onclick="setCam('side')">Side Profile</button>
        <button id="btn_cam_overhead" data-cam="overhead" onclick="setCam('overhead')">Overhead</button>
      </div>
      <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-top:14px;">4. Control Mode <span id="navBadge" style="color:#38bdf8;margin-left:6px;">[RL: TROTTING]</span></div>
      <div class="btn-row" id="navBtns">
        <button id="btn_nav_auto" data-nav="auto" class="primary" onclick="setAutoNav(true)">Autonomous End-to-End RL</button>
        <button id="btn_nav_manual" data-nav="manual" onclick="setAutoNav(false)">Manual Teleop</button>
      </div>
      <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-top:14px;">5. Jump to Course Zone</div>
      <div class="btn-row" id="zoneBtns">
        <button onclick="jumpZone('voids')">1. Abyss Void Chasms</button>
        <button onclick="jumpZone('stairs_wall')">2. Staggered 13.5-&gt;54cm Climb</button>
        <button onclick="jumpZone('cliff_leap')">3. 54cm Sheer Cliff Drop</button>
        <button onclick="jumpZone('ret_wall')">4. Return 34cm Vertical Wall</button>
        <button onclick="jumpZone('tunnel')">5. 2.4m Crouch Tunnel &amp; Void</button>
      </div>
      <button class="warn" onclick="runStressTest()">&#9889; OOD Perturbation (Ice 0.25 + 2kg Payload + 80N Kick)</button>
      <label><span>Body Height (Crouch &larr;&rarr; Stand)</span><span id="lHt">0.31 m</span></label>
      <input id="rHt" type="range" min="0.185" max="0.345" step="0.005" value="0.310" oninput="upd()" />
      <label><span>Forward Velocity vx</span><span id="lVx">0.65 m/s</span></label>
      <input id="rVx" type="range" min="-0.5" max="1.2" step="0.05" value="0.65" oninput="upd()" />
      <label><span>Lateral Velocity vy</span><span id="lVy">0.00 m/s</span></label>
      <input id="rVy" type="range" min="-0.5" max="0.5" step="0.05" value="0.0" oninput="upd()" />
      <label><span>Yaw Turn Rate</span><span id="lYaw">0.00 rad/s</span></label>
      <input id="rYaw" type="range" min="-1.0" max="1.0" step="0.05" value="0.0" oninput="upd()" />
      <label><span>Floor Friction (mu)</span><span id="lMu">0.90</span></label>
      <input id="rMu" type="range" min="0.25" max="1.35" step="0.05" value="0.9" oninput="upd()" />
      <label><span>Payload Offset (kg)</span><span id="lKg">+0.0 kg</span></label>
      <input id="rKg" type="range" min="-0.8" max="3.0" step="0.25" value="0.0" oninput="upd()" />
      <div class="btn-row" style="margin-top:14px;">
        <button class="danger" onclick="kick(0, 65)">Kick Left +Y (65 N)</button>
        <button class="danger" onclick="kick(0, -65)">Kick Right -Y (65 N)</button>
        <button class="danger" onclick="kick(-80, 0)">Push Back -X (80 N)</button>
        <button onclick="resetPose()">Reset Pose</button>
      </div>
      <p style="font-size:12px;color:#94a3b8;line-height:1.5;margin-top:12px;">
        <strong>Keyboard (Manual Teleop):</strong> <b>W/S</b> forward/back, <b>Q/E</b> steer yaw, <b>A/D</b> strafe, <b>C</b> crouch/stand, <b>X</b> zero velocity, <b>N</b> toggle Autonomous RL, <b>Space</b> kick (65 N), <b>R</b> reset.
      </p>
    </div>
  </div>
</div>
<script>
let currentAutoNav = true;
let lastCourse = '';
function highlightPolicy(pol) {
  document.querySelectorAll('#policyBtns button').forEach(b => {
    b.classList.toggle('primary', b.dataset.policy === pol);
  });
}
function highlightCourse(course) {
  document.querySelectorAll('#courseBtns button').forEach(b => {
    b.classList.toggle('primary', b.dataset.course === course);
  });
}
function highlightCam(cam) {
  document.querySelectorAll('#camBtns button').forEach(b => {
    b.classList.toggle('primary', b.dataset.cam === cam);
  });
}
function highlightNav(isAuto) {
  currentAutoNav = !!isAuto;
  document.getElementById('btn_nav_auto').classList.toggle('primary', currentAutoNav);
  document.getElementById('btn_nav_manual').classList.toggle('primary', !currentAutoNav);
}
function renderZoneButtons(zoneLabels) {
  const container = document.getElementById('zoneBtns');
  if (!container || !zoneLabels) return;
  container.innerHTML = '';
  Object.entries(zoneLabels).forEach(([key, label]) => {
    const btn = document.createElement('button');
    btn.textContent = label;
    btn.onclick = () => jumpZone(key);
    container.appendChild(btn);
  });
}
function setCourse(c) {
  highlightCourse(c);
  highlightNav(true);
  send({course: c, auto_nav: true});
}
function setPolicy(pol) {
  highlightPolicy(pol);
  send({policy: pol});
}
function setCam(cam) {
  highlightCam(cam);
  send({camera_mode: cam});
}
function setAutoNav(enabled) {
  highlightNav(enabled);
  send({auto_nav: !!enabled});
}
function jumpZone(z) {
  send({zone: z, auto_nav: true});
  highlightNav(true);
}
function syncLabels(vx, vy, yaw, mu, kg, ht) {
  document.getElementById('lVx').textContent = vx.toFixed(2) + ' m/s';
  document.getElementById('lVy').textContent = vy.toFixed(2) + ' m/s';
  document.getElementById('lYaw').textContent = yaw.toFixed(2) + ' rad/s';
  document.getElementById('lMu').textContent = mu.toFixed(2);
  document.getElementById('lKg').textContent = (kg>=0?'+':'') + kg.toFixed(2) + ' kg';
  if (typeof ht === 'number') {
    document.getElementById('lHt').textContent = ht.toFixed(2) + (ht <= 0.235 ? ' m (CROUCH)' : ' m (STAND)');
  }
}
function upd() {
  const vx = +document.getElementById('rVx').value;
  const vy = +document.getElementById('rVy').value;
  const yaw = +document.getElementById('rYaw').value;
  const mu = +document.getElementById('rMu').value;
  const kg = +document.getElementById('rKg').value;
  const ht = +document.getElementById('rHt').value;
  highlightNav(false);
  syncLabels(vx, vy, yaw, mu, kg, ht);
  send({vx, vy, yaw_rate:yaw, target_height:ht, friction:mu, payload:kg, auto_nav:false});
}
function updPhysics() {
  const mu = +document.getElementById('rMu').value;
  const kg = +document.getElementById('rKg').value;
  document.getElementById('lMu').textContent = mu.toFixed(2);
  document.getElementById('lKg').textContent = (kg>=0?'+':'') + kg.toFixed(2) + ' kg';
  send({friction:mu, payload:kg});
}
function runStressTest() {
  document.getElementById('rMu').value = 0.25;
  document.getElementById('rKg').value = 2.0;
  send({stress_test: true});
}
function resetPose() {
  fetch('/api/quadruped/reset', {method:'POST'}).catch(()=>{});
}
function send(body) {
  fetch('/api/quadruped/command', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}).catch(()=>{});
}
function kick(fx, fy) {
  fetch('/api/quadruped/kick', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({force_x:fx, force_y:fy, duration_steps:8})}).catch(()=>{});
}
document.getElementById('rMu').oninput = updPhysics;
document.getElementById('rKg').oninput = updPhysics;
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); kick(0, 65); }
  if (e.code === 'KeyW') { document.getElementById('rVx').value = 0.85; upd(); }
  if (e.code === 'KeyS') { document.getElementById('rVx').value = -0.35; upd(); }
  if (e.code === 'KeyA') { document.getElementById('rVy').value = 0.35; upd(); }
  if (e.code === 'KeyD') { document.getElementById('rVy').value = -0.35; upd(); }
  if (e.code === 'KeyQ') { document.getElementById('rYaw').value = 0.75; upd(); }
  if (e.code === 'KeyE') { document.getElementById('rYaw').value = -0.75; upd(); }
  if (e.code === 'KeyC') {
    const rHt = document.getElementById('rHt');
    rHt.value = (+rHt.value <= 0.235) ? 0.310 : 0.190;
    upd();
  }
  if (e.code === 'KeyX') {
    document.getElementById('rVx').value = 0.0;
    document.getElementById('rVy').value = 0.0;
    document.getElementById('rYaw').value = 0.0;
    upd();
  }
  if (e.code === 'KeyN') { setAutoNav(!currentAutoNav); }
  if (e.code === 'KeyR') { resetPose(); }
});
window.addEventListener('keyup', (e) => {
  if (e.code === 'KeyA' || e.code === 'KeyD') { document.getElementById('rVy').value = 0.0; upd(); }
  if (e.code === 'KeyQ' || e.code === 'KeyE') { document.getElementById('rYaw').value = 0.0; upd(); }
});
setInterval(async () => {
  try {
    const s = await (await fetch('/api/quadruped/status')).json();
    document.getElementById('sVel').textContent = s.actual_vel.vx.toFixed(2) + ' / ' + s.actual_vel.vy.toFixed(2) + ' m/s';
    document.getElementById('sZ').textContent = s.trunk_height.toFixed(2) + 'm / ' + (s.learned_lift || 0.105).toFixed(2) + 'm';
    const smEl = document.getElementById('sSmooth');
    if (smEl && typeof s.action_rate === 'number') {
      smEl.textContent = s.action_rate.toFixed(2) + ' / ' + (s.action_jerk || 0.0).toFixed(2);
    }
    if (s.nav_state) {
      const lm = (typeof s.lidar_min_m === 'number') ? (' | MIN ' + s.lidar_min_m.toFixed(2) + 'm') : '';
      document.getElementById('navBadge').textContent = '[' + s.nav_state + lm + ']';
    }
    if (typeof s.auto_nav === 'boolean') highlightNav(s.auto_nav);
    if (s.course) {
      highlightCourse(s.course);
      if (s.course !== lastCourse) {
        lastCourse = s.course;
        renderZoneButtons(s.zone_labels);
      }
    }
    if (s.auto_nav && s.command) {
      document.getElementById('rVx').value = s.command.vx;
      document.getElementById('rVy').value = s.command.vy;
      document.getElementById('rYaw').value = s.command.yaw_rate;
      if (typeof s.target_height === 'number') document.getElementById('rHt').value = s.target_height;
      syncLabels(s.command.vx, s.command.vy, s.command.yaw_rate, +document.getElementById('rMu').value, +document.getElementById('rKg').value, s.target_height);
    }
    if (s.falls) {
      const vd = s.void_deaths || {};
      document.getElementById('fDr').textContent = (s.falls.dr_ppo ?? 0) + ' / ' + (vd.dr_ppo ?? 0);
      const fDiff = document.getElementById('fDiff');
      if (fDiff) fDiff.textContent = (s.falls.diffusion ?? 0) + ' / ' + (vd.diffusion ?? 0);
      document.getElementById('fBlind').textContent = (s.falls.blind_ppo ?? 0) + ' / ' + (vd.blind_ppo ?? 0);
      document.getElementById('fCpg').textContent = (s.falls.cpg_only ?? 0) + ' / ' + (vd.cpg_only ?? 0);
    }
    highlightPolicy(s.policy_mode);
    if (s.camera_mode) highlightCam(s.camera_mode);
  } catch (_) {}
}, 350);
</script>
</body></html>"""

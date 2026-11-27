"""
Web-Based Interactive Playable Agar.io: Human vs. AI Arena (FastAPI + HTML5 Canvas).
Play live in your browser against trained PPO and Diffusion models at 30 FPS.

Controls:
- Mouse: Steer heading and regulate speed (distance from screen center regulates thrust).
- Spacebar: Tactical split attack (launches projectile cell forward).
- W key: Turbo sprint.
- R key: Respawn / Restart match.
"""

import os
import sys
import time
import math
import argparse
import logging
import threading
import json
import hashlib
import html
from pathlib import Path
from contextlib import asynccontextmanager
import torch
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Optional
from envs.arena_config import ArenaConfig
from src.arena_tactics import context
from src.learned_risk import load_policy
from src.heuristic_agent import MasterHeuristicAgarBot
from src.quadruped_web import QUADRUPED_HTML, QuadrupedWebManager
from scripts.render_agar_demo import draw_glowing_cell, draw_spiked_virus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AgarWebArena")

quadruped_mgr = None


def _get_quadruped_mgr() -> QuadrupedWebManager:
    global quadruped_mgr
    if quadruped_mgr is None:
        quadruped_mgr = QuadrupedWebManager()
    quadruped_mgr.ensure_started()
    return quadruped_mgr


@asynccontextmanager
async def lifespan(app):
    global arena_mgr, sim_thread, quadruped_mgr
    torch.set_num_threads(1)
    arena_mgr = ArenaGameManager()
    sim_thread = threading.Thread(target=arena_mgr.run_loop, daemon=True)
    sim_thread.start()
    try:
        yield
    finally:
        arena_mgr.is_running = False
        sim_thread.join(timeout=5)
        if quadruped_mgr is not None:
            quadruped_mgr.stop()
            quadruped_mgr = None


app = FastAPI(title="Playable Agar.io AI Arena", description="Human vs Trained Neural Bots", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HumanActionState:
    def __init__(self):
        self.dx = 0.0
        self.dy = 0.0
        self.split_triggered = False
        self.sprint_active = False
        self.reset_requested = False
        self.lock = threading.Lock()

    def update(self, dx: float, dy: float, split: bool, sprint: bool):
        with self.lock:
            self.dx = dx
            self.dy = dy
            if split:
                self.split_triggered = True
            self.sprint_active = sprint

    def get_action(self, current_yaw: float) -> np.ndarray:
        with self.lock:
            dist = math.hypot(self.dx, self.dy)
            if dist > 10.0:
                target_angle = math.atan2(self.dy, self.dx)
                angle_diff = (target_angle - current_yaw + np.pi) % (2.0 * np.pi) - np.pi
                steer = float(np.clip(angle_diff / (np.pi * 0.5), -1.0, 1.0))
                thrust = float(np.clip(dist / 140.0, 0.35, 1.0))
            else:
                steer = 0.0
                thrust = 0.2

            if self.sprint_active:
                thrust = 1.0

            split_val = 1.0 if self.split_triggered else 0.0
            self.split_triggered = False
            return np.array([thrust, steer, split_val], dtype=np.float32)


human_state = HumanActionState()


def _apply_live_split_instinct(obs: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Turn safe close-range mass advantages in live arena play into active split-kills."""
    out = np.asarray(action, dtype=np.float32).copy()
    mass, radius, threat, prey, post_threat, largest = context(obs)
    can_split = obs[4] > 0.5
    if not (can_split and prey[5] > 0.0):
        return out
    half = largest / 2.0
    target = float(prey[4]) * 150.0
    can_eat_with_split = (mass >= 36.0) and (half >= target + 4.0) and (half >= 1.20 * target)
    no_close_predator = (
        (threat[5] <= 0.0 or threat[5] * radius > 3.3)
        and (post_threat[5] <= 0.0 or post_threat[5] * radius > 2.8)
    )
    no_hazard = (obs[34] * radius >= 1.8) and not (obs[37] > 0.5 and obs[36] * radius < 2.2)
    if not (can_eat_with_split and no_close_predator and no_hazard):
        return out

    dist = float(prey[5]) * radius
    rel_v = np.asarray(prey[2:4], dtype=float) + (np.asarray(obs[60:62], dtype=float) if len(obs) >= 70 else 0.0)
    lead = np.asarray(prey[:2], dtype=float) * radius + rel_v * 6.0 * 0.22
    lead_angle = math.atan2(float(lead[1]), float(lead[0]))
    aim_angle = math.atan2(float(prey[1]), float(prey[0]))

    if 0.60 <= dist <= 3.30 and abs(aim_angle) <= 0.65:
        out[0] = 1.0
        out[1] = float(np.clip(lead_angle / 0.42, -1.0, 1.0))

    if 0.60 <= dist <= 2.75 and abs(aim_angle) <= 0.30:
        pos = np.array([0.35 * math.sqrt(half / 15.0) * 1.6, 0.0], dtype=float)
        target_pos = np.asarray(prey[:2], dtype=float) * radius
        target_v = rel_v * 6.0
        velocity = 4.8
        terminal = min(2.2, 1.7 * (15.0 / half) ** 0.4) * 1.35
        capture = 0.35 * math.sqrt(half / 15.0) + 0.07 * math.sqrt(max(1.0, target) / 15.0)
        for _ in range(18):
            velocity += (terminal - velocity) * (3.5 / 30.0)
            pos[0] += velocity / 30.0
            target_pos += target_v / 30.0
            if float(np.linalg.norm(pos - target_pos)) < capture * 1.05:
                out[2] = 1.0
                break
    return out


class ArenaGameManager:
    """Manages continuous environment stepping and rendering for the web stream."""

    def __init__(self):
        self.fps = 30
        self.dt = 1.0 / float(self.fps)
        self.arena_size = 18.0
        self.env = None
        self.competitors = {}
        self.latest_jpeg = None
        self.lock = threading.Lock()
        self.is_running = True
        self.last_error = None
        self.processing_fps = 0.
        self.live_split_assist = True
        self._init_arena()

    def _init_arena(self):
        self.env = ArenaConfig().make()
        self.obs_dict, _ = self.env.reset(seed=int(time.time()) % 10000)

        # Load models
        directory = Path(os.environ.get('ARENA_POLICY_DIR', os.path.join(PROJECT_ROOT, 'outputs/split_combat_v3')))
        self.model_manifest = json.loads((directory/'deployment.json').read_text())
        weights = {}
        for name, entry in self.model_manifest['models'].items():
            path = directory/entry['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError(f'Deployment checksum mismatch: {name}')
            weights[name] = path
        self.ppo_champ_1 = load_policy('ppo', weights['ppo'])
        self.ppo_champ_2 = load_policy('ppo', weights['ppo'])
        self.diff_champ_1 = load_policy('diffusion', weights['diffusion'], weights.get('critic'), seed=42)
        self.diff_champ_2 = load_policy('diffusion', weights['diffusion'], weights.get('critic'), seed=108)
        self.heuristic_apex = MasterHeuristicAgarBot(pid="player_5", profile="apex", seed=101)
        self.heuristic_hunter = MasterHeuristicAgarBot(pid="player_6", profile="hunter", seed=202)

        self.competitors = {
            "player_0": ("HUMAN (YOU)", None, (0, 215, 255)),
            "player_1": ("PPO-ALPHA", self.ppo_champ_1, (243, 156, 18)),
            "player_2": ("PPO-BETA", self.ppo_champ_2, (255, 191, 0)),
            "player_3": ("DIFFUSION-1", self.diff_champ_1, (16, 185, 129)),
            "player_4": ("DIFFUSION-2", self.diff_champ_2, (52, 211, 153)),
            "player_5": ("HEURISTIC-APEX", self.heuristic_apex, (239, 68, 68)),
            "player_6": ("HEURISTIC-HUNTER", self.heuristic_hunter, (236, 72, 153)),
        }

        # Pastel colors for food pellets
        palette = [
            (255, 179, 71), (144, 238, 144), (255, 105, 180),
            (135, 206, 250), (221, 160, 221), (255, 215, 0)
        ]
        self.food_colors = [palette[i % len(palette)] for i in range(self.env.num_food)]

    def run_loop(self):
        logger.info("Web Arena Simulation Thread started at 30 FPS.")
        frame_idx = 0
        total_w, total_h = 1200, 675
        main_w = 880
        pixels_per_meter = 38.0

        while self.is_running:
            t0 = time.perf_counter()
            try:
                if human_state.reset_requested:
                    human_state.reset_requested = False
                    self.obs_dict, _ = self.env.reset(seed=int(time.time()) % 10000)
                    for _, policy, _ in self.competitors.values():
                        if hasattr(policy, 'reset'):
                            policy.reset(seed=42)

                human_player = self.env.players["player_0"]
                h_action = human_state.get_action(human_player.yaw)

                actions = {"player_0": h_action}
                for pid in ["player_1", "player_2", "player_3", "player_4", "player_5", "player_6"]:
                    _, agent, _ = self.competitors[pid]
                    raw_bot_act = agent.predict(self.obs_dict[pid], deterministic=True)
                    actions[pid] = _apply_live_split_instinct(self.obs_dict[pid], raw_bot_act) if self.live_split_assist else raw_bot_act

                previous_deaths = {pid: p.deaths for pid, p in self.env.players.items()}
                self.obs_dict, _, _, _, _ = self.env.step(actions)
                for pid, (_, policy, _) in self.competitors.items():
                    if self.env.players[pid].deaths > previous_deaths[pid] and hasattr(policy, 'reset'):
                        policy.reset(seed=42+self.env.step_count)

                # Render Frame
                frame = np.full((total_h, total_w, 3), (11, 15, 25), dtype=np.uint8)
                main_view = frame[:, :main_w]
                cam_x, cam_y = human_player.pos
                def visible(x, y):
                    return math.hypot(x-cam_x, y-cam_y) <= human_player.vision_radius

                def w2s(wx, wy):
                    return int(main_w / 2.0 + (wx - cam_x) * pixels_per_meter), int(total_h / 2.0 - (wy - cam_y) * pixels_per_meter)

                # Arena Grid
                for gx in np.arange(-self.env.half_arena, self.env.half_arena + 0.1, 2.0):
                    cv2.line(main_view, w2s(gx, -self.env.half_arena), w2s(gx, self.env.half_arena), (22, 30, 48), 1)
                for gy in np.arange(-self.env.half_arena, self.env.half_arena + 0.1, 2.0):
                    cv2.line(main_view, w2s(-self.env.half_arena, gy), w2s(self.env.half_arena, gy), (22, 30, 48), 1)

                # Arena Wall
                cv2.rectangle(main_view, w2s(-self.env.half_arena, self.env.half_arena), w2s(self.env.half_arena, -self.env.half_arena), (239, 68, 68), 3)

                # Food Pellets
                for i, (fx, fy) in enumerate(self.env.food_positions):
                    if not visible(fx, fy):
                        continue
                    sx, sy = w2s(fx, fy)
                    if -10 <= sx < main_w + 10 and -10 <= sy < total_h + 10:
                        cv2.circle(main_view, (sx, sy), 4, self.food_colors[i % len(self.food_colors)], -1, cv2.LINE_AA)

                draw_order = sorted(self.competitors.keys(), key=lambda p: (0 if p == "player_0" else 1, self.env.players[p].mass))

                # 1. Draw Small Cells (< 36.0kg) that can shelter inside/under viruses
                for pid in draw_order:
                    player = self.env.players[pid]
                    name, _, col = self.competitors[pid]
                    for pc_idx, pc in enumerate(player.pieces):
                        if pc.mass < 36.0 and (pid == 'player_0' or visible(*pc.pos)):
                            sx, sy = w2s(pc.pos[0], pc.pos[1])
                            r_px = max(6, int(pc.radius * pixels_per_meter))
                            if -150 <= sx < main_w + 150 and -150 <= sy < total_h + 150:
                                draw_glowing_cell(
                                    main_view,
                                    center=(sx, sy),
                                    radius=r_px,
                                    color_bgr=col,
                                    name=name if pc_idx == 0 else "",
                                    mass=pc.mass,
                                    yaw=player.yaw,
                                    is_primary=(pid == "player_0")
                                )

                # 2. Draw Spiked Viruses (drawn over small sheltering cells as camouflage/shield)
                v_rot = frame_idx * 0.04
                for vx, vy, vr in self.env.viruses:
                    if not visible(vx, vy):
                        continue
                    vsx, vsy = w2s(vx, vy)
                    v_radius_px = int(vr * pixels_per_meter)
                    if -50 <= vsx < main_w + 50 and -50 <= vsy < total_h + 50:
                        draw_spiked_virus(main_view, (vsx, vsy), v_radius_px, spikes=14, angle_offset=v_rot)

                # 3. Draw Large Cells (>= 36.0kg)
                for pid in draw_order:
                    player = self.env.players[pid]
                    name, _, col = self.competitors[pid]
                    for pc_idx, pc in enumerate(player.pieces):
                        if pc.mass >= 36.0 and (pid == 'player_0' or visible(*pc.pos)):
                            sx, sy = w2s(pc.pos[0], pc.pos[1])
                            r_px = max(6, int(pc.radius * pixels_per_meter))
                            if -150 <= sx < main_w + 150 and -150 <= sy < total_h + 150:
                                draw_glowing_cell(
                                    main_view,
                                    center=(sx, sy),
                                    radius=r_px,
                                    color_bgr=col,
                                    name=name if pc_idx == 0 else "",
                                    mass=pc.mass,
                                    yaw=player.yaw,
                                    is_primary=(pid == "player_0")
                                )

                # HUD Panel (Right Side)
                hud_view = frame[:, main_w:]
                cv2.line(frame, (main_w, 0), (main_w, total_h), (30, 41, 59), 2)
                cv2.putText(hud_view, "AGAR.IO BATTLEGROUND", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (56, 189, 248), 2, cv2.LINE_AA)
                cv2.putText(hud_view, "2 PPO + 2 DIFF + 2 HEURISTIC + YOU", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (148, 163, 184), 1, cv2.LINE_AA)
                assist_txt = "BOT SPLIT: LIVE ASSIST ON" if self.live_split_assist else "BOT SPLIT: STRICT V3 POLICY"
                assist_col = (245, 158, 11) if self.live_split_assist else (52, 211, 153)
                cv2.putText(hud_view, assist_txt, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.32, assist_col, 1, cv2.LINE_AA)

                # Human Stats Card
                cv2.rectangle(hud_view, (15, 72), (total_w - main_w - 15, 186), (15, 23, 42), -1)
                cv2.rectangle(hud_view, (15, 72), (total_w - main_w - 15, 186), (56, 189, 248), 1)
                cv2.putText(hud_view, "PILOT TELEMETRY", (25, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (56, 189, 248), 1, cv2.LINE_AA)
                cv2.putText(hud_view, f"MASS: {human_player.mass:.1f} kg", (25, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(hud_view, f"PIECES: {len(human_player.pieces)}/4", (25, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (203, 213, 225), 1, cv2.LINE_AA)
                cv2.putText(hud_view, f"KILLS: {human_player.kills} | DEATHS: {human_player.deaths}", (25, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (52, 211, 153), 1, cv2.LINE_AA)

                # Leaderboard
                cv2.putText(hud_view, "LIVE LEADERBOARD", (20, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (248, 250, 252), 1, cv2.LINE_AA)
                ranked_pids = sorted(self.competitors.keys(), key=lambda p: self.env.players[p].mass, reverse=True)
                for idx, pid in enumerate(ranked_pids):
                    p_obj = self.env.players[pid]
                    p_name, _, p_col = self.competitors[pid]
                    y_pos = 242 + idx * 30
                    bar_w = int(min(1.0, p_obj.mass / 140.0) * (total_w - main_w - 60))
                    cv2.rectangle(hud_view, (20, y_pos - 14), (20 + bar_w, y_pos - 2), (26, 36, 56), -1)
                    cv2.circle(hud_view, (28, y_pos - 8), 4, p_col, -1)
                    text = f"#{idx+1} {p_name}: {p_obj.mass:.1f}kg"
                    cv2.putText(hud_view, text, (40, y_pos - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (241, 245, 249), 1, cv2.LINE_AA)

                # Controls Help
                cv2.putText(hud_view, "CONTROLS:", (20, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)
                cv2.putText(hud_view, "- Mouse Move : Steer & Speed", (20, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (203, 213, 225), 1, cv2.LINE_AA)
                cv2.putText(hud_view, "- SPACEBAR   : Tactical Split", (20, 528), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (203, 213, 225), 1, cv2.LINE_AA)
                cv2.putText(hud_view, "- W key      : Sprint", (20, 551), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (203, 213, 225), 1, cv2.LINE_AA)
                cv2.putText(hud_view, "- R key      : Respawn", (20, 574), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (203, 213, 225), 1, cv2.LINE_AA)

                # Encode JPEG
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.lock:
                    self.latest_jpeg = jpeg.tobytes()

                frame_idx += 1
                self.processing_fps = .95*self.processing_fps + .05/min(10, max(.001, time.perf_counter()-t0))
            except Exception as e:
                logger.error(f"Error in simulation loop: {e}", exc_info=True)
                self.last_error = str(e)
                self.is_running = False
                break

            elapsed = time.perf_counter() - t0
            sleep_time = max(0.001, (1.0 / float(self.fps)) - elapsed)
            time.sleep(sleep_time)


arena_mgr = None
sim_thread = None


@app.get('/status')
async def arena_status():
    return {'ready': arena_mgr.is_running and arena_mgr.latest_jpeg is not None,
            'error': arena_mgr.last_error, 'observation_version': 2,
            'control_dt': arena_mgr.env.dt, 'simulation_seconds': arena_mgr.env.step_count*arena_mgr.env.dt,
            'processing_capacity_fps': round(arena_mgr.processing_fps, 1),
            'split_control': arena_mgr.model_manifest.get('split_control', 'legacy_risk_filter'),
            'live_split_assist': bool(arena_mgr.live_split_assist),
            'acceptance_status': arena_mgr.model_manifest.get('acceptance_status', 'accepted'),
            'models': arena_mgr.model_manifest['models']}


class CombatAssistInput(BaseModel):
    enabled: bool


@app.post("/combat_assist")
async def toggle_combat_assist(cfg: CombatAssistInput):
    arena_mgr.live_split_assist = bool(cfg.enabled)
    return {"status": "ok", "live_split_assist": arena_mgr.live_split_assist}


class ControlInput(BaseModel):
    dx: float
    dy: float
    split: bool = False
    sprint: bool = False


@app.post("/action")
async def update_action(ctrl: ControlInput):
    human_state.update(dx=ctrl.dx, dy=-ctrl.dy, split=ctrl.split, sprint=ctrl.sprint)
    return {"status": "ok"}


@app.post("/reset")
async def reset_match():
    human_state.reset_requested = True
    return {"status": "resetting"}


@app.get("/stream")
async def video_feed():
    def frame_generator():
        while True:
            with arena_mgr.lock:
                jpg = arena_mgr.latest_jpeg
            if jpg:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.033)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


class QuadrupedCommandInput(BaseModel):
    vx: Optional[float] = None
    vy: Optional[float] = None
    yaw_rate: Optional[float] = None
    target_height: Optional[float] = None
    friction: Optional[float] = None
    payload: Optional[float] = None
    policy: Optional[str] = None
    camera_mode: Optional[str] = None
    stress_test: Optional[bool] = None
    auto_nav: Optional[bool] = None
    course: Optional[str] = None
    zone: Optional[str] = None


class QuadrupedKickInput(BaseModel):
    force_x: float = 0.0
    force_y: float = 65.0
    duration_steps: int = 8


@app.get("/", response_class=HTMLResponse)
@app.get("/quadruped", response_class=HTMLResponse)
async def serve_quadruped():
    _get_quadruped_mgr()
    return HTMLResponse(QUADRUPED_HTML)


@app.get("/api/quadruped/status")
async def quadruped_status():
    return _get_quadruped_mgr().status_snapshot()


@app.post("/api/quadruped/command")
async def quadruped_command(ctrl: QuadrupedCommandInput):
    _get_quadruped_mgr().set_controls(
        vx=ctrl.vx, vy=ctrl.vy, yaw_rate=ctrl.yaw_rate,
        target_height=ctrl.target_height,
        friction=ctrl.friction, payload=ctrl.payload, policy=ctrl.policy,
        camera_mode=ctrl.camera_mode, stress_test=ctrl.stress_test,
        auto_nav=ctrl.auto_nav, course=ctrl.course, zone=ctrl.zone,
    )
    return {"status": "ok"}


@app.post("/api/quadruped/kick")
async def quadruped_kick(kick: QuadrupedKickInput):
    _get_quadruped_mgr().kick(kick.force_x, kick.force_y, kick.duration_steps)
    return {"status": "kicked", "force": [kick.force_x, kick.force_y]}


@app.post("/api/quadruped/reset")
async def quadruped_reset():
    _get_quadruped_mgr().request_reset()
    return {"status": "resetting"}


@app.get("/api/quadruped/stream")
async def quadruped_stream():
    mgr = _get_quadruped_mgr()

    def frame_generator():
        while mgr.is_running:
            with mgr.lock:
                jpg = mgr.latest_jpeg
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.04)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/arena", response_class=HTMLResponse)
async def serve_arena():
    page="""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Playable Agar.io // Human vs Trained AI Bots</title>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Inter:wght@500;700&display=swap" rel="stylesheet">
  <style>
    * { margin:0; padding:0; box-sizing:border-box; }
    body { background:#030712; color:#f8fafc; font-family:'Inter', sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:100vh; overflow:hidden; }
    header { width:100%; max-width:1200px; padding:12px 16px; display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; font-family:'JetBrains Mono', monospace; font-size:13px; }
    #arenaContainer { position:relative; width:1200px; height:675px; background:#000; border:1px solid #334155; border-radius:8px; overflow:hidden; box-shadow:0 20px 40px rgba(0,0,0,0.8); cursor:crosshair; }
    #arenaImg { width:100%; height:100%; object-fit:contain; }
    footer { margin-top:12px; font-family:'JetBrains Mono', monospace; font-size:12px; color:#94a3b8; display:flex; gap:20px; }
    .badge { background:rgba(56,189,248,0.15); border:1px solid rgba(56,189,248,0.3); color:#38bdf8; padding:2px 8px; border-radius:4px; }
  </style>
</head>
<body>
  <header>
    <div><strong style="color:#38bdf8;">AGAR.IO BATTLEGROUND</strong> // Human vs. 2 PPO + 2 Diffusion + 2 Heuristics</div>
    <div><a href="/" style="background:#0284c7;color:#fff;padding:4px 10px;border-radius:5px;text-decoration:none;margin-right:10px;">&larr; 3D MuJoCo Quadruped</a>STATUS: <span class="badge">LIVE 30 FPS</span></div>
  </header>

  <div id="arenaContainer">
    <img id="arenaImg" src="/stream" alt="Live Arena Stream" />
  </div>

  <footer>
    <span>Steer: <strong>Move Mouse</strong></span>
    <span>Split Attack: <strong>SPACEBAR</strong></span>
    <span>Turbo Sprint: <strong>Hold W</strong></span>
    <button id="btnAssist" style="background:#b45309; color:#fff; border:none; padding:3px 10px; border-radius:4px; cursor:pointer; font-family:'JetBrains Mono', monospace; font-size:12px;">LIVE SPLIT ASSIST: ON</button>
    <button id="btnRespawn" style="background:#0284c7; color:#fff; border:none; padding:3px 10px; border-radius:4px; cursor:pointer; font-family:'JetBrains Mono', monospace; font-size:12px; transition:background 0.15s;">RESPAWN (R)</button>
  </footer>

  <script>
    const container = document.getElementById('arenaContainer');
    const btnRespawn = document.getElementById('btnRespawn');
    const btnAssist = document.getElementById('btnAssist');
    let assistOn = true;
    let isSprint = false;
    let isSplitPending = false;
    let lastDx = 0;
    let lastDy = 0;

    if (btnAssist) {
      btnAssist.addEventListener('click', () => {
        assistOn = !assistOn;
        btnAssist.textContent = 'LIVE SPLIT ASSIST: ' + (assistOn ? 'ON' : 'OFF');
        btnAssist.style.background = assistOn ? '#b45309' : '#334155';
        fetch('/combat_assist', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: assistOn }) }).catch(() => {});
      });
    }

    // Center of main game viewport (880px of 1200px)
    const mainViewW = 880;
    const mainViewH = 675;

    function sendAction(dx, dy, split = false, sprint = false) {
      fetch('/action', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dx: dx, dy: dy, split: split, sprint: sprint })
      }).catch(() => {});
    }

    container.addEventListener('mousemove', (e) => {
      const rect = container.getBoundingClientRect();
      const scaleX = 1200 / rect.width;
      const scaleY = 675 / rect.height;
      const mouseX = (e.clientX - rect.left) * scaleX;
      const mouseY = (e.clientY - rect.top) * scaleY;

      lastDx = mouseX - (mainViewW / 2.0);
      lastDy = mouseY - (mainViewH / 2.0);
    });

    // Steady 30 FPS client heartbeat loop
    setInterval(() => {
      sendAction(lastDx, lastDy, isSplitPending, isSprint);
      isSplitPending = false;
    }, 33);

    if (btnRespawn) {
      btnRespawn.addEventListener('click', () => {
        fetch('/reset', { method: 'POST' }).catch(() => {});
      });
    }

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        isSplitPending = true;
        sendAction(lastDx, lastDy, true, isSprint);
      } else if (e.code === 'KeyW') {
        isSprint = true;
      } else if (e.code === 'KeyR') {
        fetch('/reset', { method: 'POST' }).catch(() => {});
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.code === 'KeyW') {
        isSprint = false;
      }
    });
  </script>
</body>
</html>
"""
    if arena_mgr.model_manifest.get('acceptance_status','accepted')!='accepted':
        warning=html.escape(arena_mgr.model_manifest.get('warning',
            'Experimental learned splits: survival regression under evaluation.'))
        page=page.replace('<body>',f'<body><div style="position:fixed;top:0;left:0;right:0;z-index:100;padding:8px;text-align:center;background:#fff4cc;color:#513c00;font:13px sans-serif">{warning}</div>',1)
    return HTMLResponse(page)


def main():
    parser = argparse.ArgumentParser(description="Agar.io Interactive Web Arena")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface")
    parser.add_argument("--port", type=int, default=8080, help="Port to run web game on")
    parser.add_argument('--policy-dir', default=os.path.join(PROJECT_ROOT, 'outputs/split_combat_v3'))
    args = parser.parse_args()
    os.environ['ARENA_POLICY_DIR'] = args.policy_dir

    print("\n" + "=" * 70)
    print("  SIM2REAL ROBOTICS LAB // MUJOCO QUADRUPED & MULTI-AGENT ARENA SERVER")
    print("=" * 70)
    print(f"  • 3D MuJoCo Quadruped : http://{args.host}:{args.port}/")
    print(f"  • 2D Agar.io Arena    : http://{args.host}:{args.port}/arena")
    print("=" * 70 + "\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

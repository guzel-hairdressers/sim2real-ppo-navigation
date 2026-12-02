"""Unit tests for End-to-End Perceptive MuJoCo Quadruped Parkour RL, Dual-Stream Actor & Web Endpoints."""
import os
import tempfile
import time
import unittest

from fastapi.testclient import TestClient
import mujoco
import numpy as np
import torch

from envs.mujoco_quadruped_env import COURSE_FILES, MuJoCoQuadrupedEnv
from scripts.play_agar_web import app
from src.quadruped_actor_critic import (
    AsymmetricQuadrupedActorCritic,
    export_quadruped_onnx,
)
from src.quadruped_diffusion import QuadrupedDiffusionController
from src.quadruped_web import QuadrupedWebManager


class MuJoCoQuadrupedTests(unittest.TestCase):
    def test_all_courses_blind_zeroing_and_onnx_export(self):
        for course in ("void_parkour", "staggered_tower", "full_gauntlet", "hurdle_tunnel"):
            self.assertIn(course, COURSE_FILES)
            env = MuJoCoQuadrupedEnv(course=course, domain_randomization=True, random_pushes=False, max_steps=60)
            obs, info = env.reset(seed=7)
            self.assertEqual(obs.shape, (91,))
            self.assertEqual(info["privileged_obs"].shape, (100,))
            self.assertEqual(env.action_dim, 17)
            self.assertTrue(0.35 <= info["friction"] <= 1.40)

            o2, r2, _, _, _ = env.step(np.zeros(17, dtype=np.float32))
            self.assertEqual(o2.shape, (91,))
            self.assertTrue(np.isfinite(r2))
            # Legacy 12-dim action vector remains safely compatible
            o3, _, _, _, _ = env.step(np.zeros(12, dtype=np.float32))
            self.assertEqual(o3.shape, (91,))
            env.close()

        # Verify blind_mode strictly zeros all 36 exteroceptive raycast features
        env_blind = MuJoCoQuadrupedEnv(course="full_gauntlet", blind_mode=True, domain_randomization=False)
        obs_b, _ = env_blind.reset(seed=3, options={"nominal": True, "spawn_xy": (7.60, -2.80), "spawn_yaw": float(np.pi)})
        self.assertTrue(np.all(obs_b[55:] == 0.0))
        env_blind.close()

        model = AsymmetricQuadrupedActorCritic(obs_dim=91, priv_dim=100, action_dim=17)
        obs_t = torch.zeros((4, 91), dtype=torch.float32)
        priv_t = torch.zeros((4, 100), dtype=torch.float32)
        act, logp, ent, val = model.get_action_and_value(obs_t, priv_t)
        self.assertEqual(act.shape, (4, 17))
        self.assertEqual(val.shape, (4,))
        self.assertEqual(logp.shape, (4,))
        self.assertEqual(ent.shape, (4,))
        with tempfile.TemporaryDirectory() as td:
            out_onnx = os.path.join(td, "policy.onnx")
            export_quadruped_onnx(model, out_onnx)
            self.assertTrue(os.path.exists(out_onnx))

    def test_limb_collision_bitmasks_and_perceptive_raycasts(self):
        env = MuJoCoQuadrupedEnv(course="full_gauntlet", domain_randomization=False, random_pushes=False, max_steps=120)
        for leg in ("FL", "FR", "RL", "RR"):
            for part in ("hip_geom", "thigh_geom", "calf_geom", "foot"):
                gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_{part}")
                self.assertEqual(int(env.model.geom_contype[gid]), 2)
                self.assertEqual(int(env.model.geom_conaffinity[gid]), 1)
                self.assertEqual(int(env.model.geom_group[gid]), 1)

        block_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "block_fl")
        self.assertEqual(int(env.model.geom_group[block_gid]), 2)
        self.assertEqual(int(env.model.geom_contype[block_gid]), 1)
        self.assertEqual(int(env.model.geom_conaffinity[block_gid]), 2)

        trunk_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_core")
        self.assertAlmostEqual(float(env.model.geom_friction[trunk_gid, 0]), 0.12, places=3)

        # 1. Terrain elevation probes detect sheer 40.5cm cliff drop ahead from plateau (x=3.68m)
        env.reset(seed=7, options={"nominal": True, "spawn_xy": (3.68, 0.0), "spawn_yaw": 0.0})
        perc_cliff = env.scan_perception()
        self.assertEqual(perc_cliff.shape, (36,))
        self.assertLess(float(np.min(perc_cliff[:21])), -0.25)

        # 2. Wall LiDAR detects chicane_wall_1 at (9.65, 0.82) while forward overhang rays stay clear (1.0)
        env.reset(seed=7, options={"nominal": True, "spawn_xy": (8.70, 0.82), "spawn_yaw": 0.0})
        perc_wall = env.scan_perception()
        self.assertTrue(np.allclose(perc_wall[25:27], [1.0, 1.0]))
        _, ranges = env.scan_lidar(n_rays=17, fov_deg=170.0, max_range=3.5)
        center_range = float(ranges[len(ranges) // 2])
        self.assertGreater(center_range, 0.40)
        self.assertLess(center_range, 1.05)

        # 3. Overhead scan detects 0.335m tunnel roof while horizontal LiDAR passes cleanly through open sides
        env.reset(seed=7, options={"nominal": True, "spawn_xy": (9.75, -2.80), "spawn_yaw": float(np.pi)})
        perc_pre_tun = env.scan_perception()
        self.assertLess(float(np.min(perc_pre_tun[25:27])), 0.40)

        env.reset(seed=7, options={"nominal": True, "spawn_xy": (7.60, -2.80), "spawn_yaw": float(np.pi)})
        perc_tun = env.scan_perception()
        self.assertLess(float(np.min(perc_tun[21:25])), 0.50)

        # 4. Open-void rays return -2.0 sentinel while sheer 1.00m solid drop returns [-1.25, -0.75] & zero down-steps exist
        env_void = MuJoCoQuadrupedEnv(course="void_parkour", domain_randomization=False, random_pushes=False, max_steps=120)
        for deleted_vp in ("step_land_1", "step_land_2"):
            self.assertEqual(mujoco.mj_name2id(env_void.model, mujoco.mjtObj.mjOBJ_GEOM, deleted_vp), -1)
        env_void.reset(seed=7, options={"nominal": True, "spawn_xy": (1.36, 0.0), "spawn_yaw": 0.0})
        perc_void = env_void.scan_perception()
        self.assertLess(float(np.min(perc_void[:21])), -1.80)
        env_void.data.qpos[2] = -0.40
        mujoco.mj_forward(env_void.model, env_void.data)
        _, _, term_void, _, info_void = env_void.step(np.zeros(17, dtype=np.float32))
        self.assertTrue(term_void)
        self.assertTrue(info_void["died_in_void"])
        env_void.close()

        env_twr = MuJoCoQuadrupedEnv(course="staggered_tower", domain_randomization=False, random_pushes=False, max_steps=120)
        for deleted_twr in ("step_down_1", "step_down_2", "step_down_3", "ret_step_land", "ret_step_land_2"):
            self.assertEqual(mujoco.mj_name2id(env_twr.model, mujoco.mjtObj.mjOBJ_GEOM, deleted_twr), -1)
        top_gid = mujoco.mj_name2id(env_twr.model, mujoco.mjtObj.mjOBJ_GEOM, "step_t7_top")
        self.assertGreaterEqual(top_gid, 0)
        self.assertAlmostEqual(float(env_twr.model.geom_pos[top_gid, 2] + env_twr.model.geom_size[top_gid, 2]), 1.00, places=3)
        env_twr.reset(seed=7, options={"nominal": True, "spawn_xy": (7.70, 0.0), "spawn_yaw": 0.0})
        perc_drop = env_twr.scan_perception()
        self.assertLess(float(np.min(perc_drop[:21])), -0.85)
        self.assertGreater(float(np.min(perc_drop[:21])), -1.35)
        env_twr.close()
        self.assertEqual(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "stair_drop_1"), -1)
        # When crouched inside tunnel (trunk_z=0.20m), scan_overhead detects roof directly above
        env.data.qpos[2] = 0.20
        mujoco.mj_forward(env.model, env.data)
        _, ov_up = env.scan_overhead(max_range=2.0)
        _, tun_lidar = env.scan_lidar(n_rays=17, fov_deg=170.0, max_range=3.5)
        self.assertLess(ov_up, 0.19)
        self.assertGreater(float(tun_lidar[len(tun_lidar) // 2]), 1.0)
        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        env.close()

    def test_end_to_end_rl_conquers_voids_tower_and_tunnel(self):
        mgr = QuadrupedWebManager()
        self.assertIsNotNone(mgr.dr_agent)
        self.assertFalse(mgr.env.manual_override)
        self.assertEqual(mgr.env.obs_dim, 91)
        self.assertEqual(mgr.env.action_dim, 17)

        # 1. Staggered Tower: 7-step climb to 1.00m summit + sheer 1.00m cliff drop to flat ground without falling or void death
        mgr._reset_seed = 203
        mgr.set_controls(course="staggered_tower", zone="tower", auto_nav=True)
        peak_z = 0.0
        for _ in range(500):
            act = mgr._select_action(mgr.obs)
            mgr.obs, _, term, _, info = mgr.env.step(act)
            peak_z = max(peak_z, float(info["trunk_height"]))
            self.assertFalse(term)
            self.assertFalse(info["died_in_void"])
            if float(mgr.env.data.qpos[0]) >= 9.00 and float(mgr.env.data.qpos[2]) < 0.55:
                break
        self.assertGreaterEqual(peak_z, 1.22)
        self.assertGreaterEqual(float(mgr.env.data.qpos[0]), 9.00)

        # 2. Hurdle & Tunnel course: 3.2m crouch tunnel with zero roof hits
        mgr._reset_seed = 200
        mgr.set_controls(course="hurdle_tunnel", zone="tunnel", auto_nav=True)
        roof_hits = 0
        max_tun_x = 4.95
        for _ in range(500):
            act = mgr._select_action(mgr.obs)
            mgr.obs, _, term, _, info = mgr.env.step(act)
            self.assertFalse(term)
            max_tun_x = max(max_tun_x, float(info["trunk_pos"][0]))
            if info["roof_hit"]:
                roof_hits += 1
            if max_tun_x > 9.45:
                break
        self.assertEqual(roof_hits, 0)
        self.assertGreater(max_tun_x, 9.45)

        # 2b. Autonomous full-lap completion without stalling on hurdle_tunnel and full_gauntlet
        for lap_course, lap_seed in (("hurdle_tunnel", 200), ("full_gauntlet", 202)):
            mgr._reset_seed = lap_seed
            mgr.set_controls(course=lap_course, auto_nav=True)
            mgr._reset_env_locked(spawn_xy=(0.10, 0.00), spawn_yaw=0.0, wp_idx=0)
            n_wp = len(mgr.env.waypoints)
            max_wp = 0
            lap_done = False
            lap_roof = 0
            for _ in range(1600):
                act = mgr._select_action(mgr.obs)
                mgr.obs, _, term, trunc, info = mgr.env.step(act)
                if info["roof_hit"]:
                    lap_roof += 1
                self.assertFalse(term)
                if mgr.env._wp_idx > max_wp and not (max_wp == 0 and mgr.env._wp_idx > n_wp - 3):
                    max_wp = mgr.env._wp_idx
                if max_wp >= n_wp - 2 and mgr.env._wp_idx == 0:
                    lap_done = True
                    break
                if trunc:
                    break
            self.assertTrue(lap_done, f"Did not finish autonomous lap on {lap_course}")
            self.assertEqual(lap_roof, 0)

        # 2c. 1D-CNN Receding-Horizon Diffusion Controller: latency, sheer 1.00m drop & 0.275m tunnel
        self.assertIsNotNone(mgr.diffusion_agent)
        diff_ctrl = QuadrupedDiffusionController.from_checkpoint(
            os.path.join(os.path.dirname(__file__), "..", "outputs", "quadruped_diffusion_best.pt")
        )
        self.assertLess(diff_ctrl.benchmark_latency_ms(20), 25.0)
        mgr._reset_seed = 200
        mgr.set_controls(policy="diffusion", course="staggered_tower", zone="sheer_drop", auto_nav=True)
        for _ in range(280):
            act = mgr._select_action(mgr.obs)
            self.assertEqual(act.shape, (17,))
            mgr.obs, _, term, _, info = mgr.env.step(act)
            self.assertFalse(term)
            if float(mgr.env.data.qpos[0]) >= 9.25:
                break
        self.assertGreaterEqual(float(mgr.env.data.qpos[0]), 9.25)

        mgr._reset_seed = 200
        mgr.set_controls(policy="diffusion", course="hurdle_tunnel", zone="tunnel", auto_nav=True)
        diff_roof = 0
        max_dx = 4.95
        for _ in range(420):
            act = mgr._select_action(mgr.obs)
            mgr.obs, _, term, _, info = mgr.env.step(act)
            self.assertFalse(term)
            if info["roof_hit"]:
                diff_roof += 1
            max_dx = max(max_dx, float(info["trunk_pos"][0]))
            if max_dx > 9.45:
                break
        self.assertEqual(diff_roof, 0)
        self.assertGreater(max_dx, 9.45)
        mgr.set_controls(policy="dr_ppo", auto_nav=True)

        # 3. Verify stall detector triggers cleanly when robot stops making XY progress
        env_stall = MuJoCoQuadrupedEnv(course="full_gauntlet", domain_randomization=False, random_pushes=False, terminate_on_stall=True, max_steps=200)
        env_stall.reset(seed=1, options={"nominal": True, "spawn_xy": (0.25, 0.00), "spawn_yaw": 0.0, "manual": True})
        env_stall.set_command(0.0, 0.0, 0.0, target_height=0.305, manual=True)
        stalled_flag = False
        for _ in range(120):
            _, _, term, _, info = env_stall.step(np.zeros(17, dtype=np.float32))
            if term and info.get("stalled"):
                stalled_flag = True
                break
        env_stall.close()
        self.assertTrue(stalled_flag)
        mgr.stop()

    def test_quadruped_web_endpoints_and_course_switching(self):
        with TestClient(app) as client:
            res_root = client.get("/")
            self.assertEqual(res_root.status_code, 200)
            self.assertIn("MuJoCo", res_root.text)
            self.assertIn('href="/arena"', res_root.text)
            self.assertEqual(client.get("/quadruped").status_code, 200)
            self.assertEqual(client.get("/arena").status_code, 200)

            deadline = time.monotonic() + 3.0
            st = {}
            while time.monotonic() < deadline:
                st = client.get("/api/quadruped/status").json()
                if st.get("ready"):
                    break
                time.sleep(0.05)
            self.assertTrue(st.get("ready"))
            self.assertIsNone(st.get("error"))
            self.assertEqual(st.get("course"), "void_parkour")
            self.assertIn("zones", st)
            self.assertIn("nav_state", st)
            self.assertIn("target_height", st)
            self.assertIn("void_deaths", st)
            self.assertIn("died_in_void", st)
            self.assertIn("action_rate", st)
            self.assertIn("action_jerk", st)

            # Switch courses live across all 4 parkour courses
            self.assertEqual(client.post("/api/quadruped/command", json={"course": "staggered_tower", "auto_nav": True}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("course"), "staggered_tower")
            self.assertEqual(client.post("/api/quadruped/command", json={"course": "hurdle_tunnel", "zone": "tunnel"}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("course"), "hurdle_tunnel")
            self.assertEqual(client.post("/api/quadruped/command", json={"course": "full_gauntlet"}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("course"), "full_gauntlet")
            self.assertEqual(client.post("/api/quadruped/command", json={"course": "void_parkour"}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("course"), "void_parkour")

            # Policy ablation & diffusion switch + manual teleop
            self.assertEqual(client.post("/api/quadruped/command", json={"policy": "diffusion"}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("policy_mode"), "diffusion")
            self.assertEqual(client.post("/api/quadruped/command", json={"policy": "blind_ppo"}).status_code, 200)
            self.assertEqual(client.get("/api/quadruped/status").json().get("policy_mode"), "blind_ppo")
            self.assertEqual(
                client.post(
                    "/api/quadruped/command",
                    json={"vx": 0.9, "vy": -0.1, "yaw_rate": 0.2, "friction": 0.4, "payload": 1.5, "policy": "dr_ppo", "auto_nav": False},
                ).status_code,
                200,
            )
            self.assertFalse(client.get("/api/quadruped/status").json()["auto_nav"])
            self.assertEqual(client.post("/api/quadruped/command", json={"auto_nav": True}).status_code, 200)
            self.assertTrue(client.get("/api/quadruped/status").json()["auto_nav"])
            self.assertEqual(client.post("/api/quadruped/kick", json={"force_x": 0.0, "force_y": 65.0, "duration_steps": 6}).status_code, 200)
            self.assertEqual(client.post("/api/quadruped/reset").status_code, 200)

    def test_terrain_contact_friction_updates_and_preserves_ice(self):
        for course in ("void_parkour", "staggered_tower"):
            env = MuJoCoQuadrupedEnv(course=course, domain_randomization=False, random_pushes=False)
            self.assertGreater(len(env._terrain_geom_ids), 0)
            env.set_physics_params(friction=0.45)
            for tid in env._terrain_geom_ids:
                self.assertAlmostEqual(float(env.model.geom_friction[tid, 0]), 0.45, places=4)
            for fid in env.foot_geom_ids:
                self.assertAlmostEqual(float(env.model.geom_friction[fid, 0]), 0.45, places=4)
            env.close()

        env_fg = MuJoCoQuadrupedEnv(course="full_gauntlet", domain_randomization=False, random_pushes=False)
        ice_gids = [
            gid
            for gid in range(env_fg.model.ngeom)
            if "ice" in (mujoco.mj_id2name(env_fg.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
        ]
        self.assertGreater(len(ice_gids), 0)
        init_ice = {gid: float(env_fg.model.geom_friction[gid, 0]) for gid in ice_gids}
        env_fg.set_physics_params(friction=0.75)
        for gid in ice_gids:
            self.assertAlmostEqual(float(env_fg.model.geom_friction[gid, 0]), init_ice[gid], places=4)
        env_fg.close()

    def test_gae_truncation_bootstrapping_and_rms_freeze(self):
        from scripts.train_quadruped_ppo import compute_gae_with_truncation

        rew = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
        val = torch.tensor([[0.5], [999.0]], dtype=torch.float32)
        term = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        done = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
        next_val = torch.tensor([50.0], dtype=torch.float32)
        final_val = torch.tensor([[10.0], [10.0]], dtype=torch.float32)

        adv, ret = compute_gae_with_truncation(
            rew, val, term, done, next_val, final_val, gamma=0.99, gae_lambda=0.95
        )
        # Step 0 truncated: must bootstrap final_val[0]=10.0 without leaking val[1]=999.0 or adv[1]
        expected_adv0 = 1.0 + 0.99 * 10.0 - 0.5
        # Step 1 terminated: must bootstrap 0.0
        expected_adv1 = 2.0 + 0.0 - 999.0
        self.assertAlmostEqual(float(adv[0, 0]), expected_adv0, places=5)
        self.assertAlmostEqual(float(adv[1, 0]), expected_adv1, places=5)
        self.assertAlmostEqual(float(ret[0, 0]), expected_adv0 + 0.5, places=5)

        agent = AsymmetricQuadrupedActorCritic(obs_dim=91, priv_dim=100, action_dim=17)
        self.assertEqual(agent.obs_count.dtype, torch.float64)
        obs_b = torch.randn((8, 91), dtype=torch.float32)
        priv_b = torch.randn((8, 100), dtype=torch.float32)
        with torch.no_grad():
            act, logp_old, _, _ = agent.get_action_and_value(obs_b, priv_b)
        _, logp_new, _, _ = agent.get_action_and_value(obs_b, priv_b, act)
        ratio = (logp_new - logp_old).exp()
        self.assertLess(float((ratio - 1.0).abs().max().item()), 1e-6)

        best_pt = os.path.join(os.path.dirname(__file__), "..", "outputs", "quadruped_ppo_best.pt")
        if os.path.exists(best_pt):
            ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            agent.load_state_dict(ckpt["state_dict"])
            self.assertEqual(agent.obs_count.dtype, torch.float64)
            self.assertTrue(torch.all(torch.isfinite(agent.obs_mean)))


if __name__ == "__main__":
    unittest.main()

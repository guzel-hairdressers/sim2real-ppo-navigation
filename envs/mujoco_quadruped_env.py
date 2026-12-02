"""Genuine 3D MuJoCo End-to-End Perceptive Parkour Quadruped Environment (50 Hz over 200 Hz)."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_XML_PATH = os.path.join(PROJECT_ROOT, "assets", "course_void_parkour.xml")

COURSE_FILES: Dict[str, str] = {
    "void_parkour": os.path.join(PROJECT_ROOT, "assets", "course_void_parkour.xml"),
    "staggered_tower": os.path.join(PROJECT_ROOT, "assets", "course_staggered_tower.xml"),
    "full_gauntlet": os.path.join(PROJECT_ROOT, "assets", "quadruped_go2.xml"),
    "hurdle_tunnel": os.path.join(PROJECT_ROOT, "assets", "course_hurdle_tunnel.xml"),
}

COURSE_LABELS: Dict[str, str] = {
    "void_parkour": "1. Void Chasms & 54cm Sheer Cliff",
    "staggered_tower": "2. 1.0m Vertical Tower & Sheer Drop",
    "full_gauntlet": "3. Full 5-Zone Gauntlet (40.5cm Sheer)",
    "hurdle_tunnel": "4. 34cm Vertical Wall & 3.2m Tunnel",
}

COURSE_WAYPOINTS: Dict[str, List[Tuple[float, float]]] = {
    "void_parkour": [
        (1.60, 0.00),    # 0: Leap Void 1 (0.20m)
        (2.91, 0.00),    # 1: Leap Void 2 (0.22m)
        (4.72, 0.00),    # 2: Leap Void 3 -> approach apron
        (5.42, -0.08),   # 3: Step 1 (13.5cm, staggered -Y)
        (6.22, 0.08),    # 4: Step 2a (27cm, staggered +Y)
        (7.07, 0.00),    # 5: Leap Mid-Stair Void -> Step 2b (27cm)
        (7.72, -0.08),   # 6: Step 3 (40.5cm, staggered -Y)
        (8.77, 0.00),    # 7: Step 4 summit (54cm cliff plateau)
        (10.10, 0.00),   # 8: Sheer 54cm cliff drop -> flat drop deck
        (11.95, 0.00),   # 9: East deck turnaround entry
        (11.95, -2.80),  # 10: Return deck entry
        (9.85, -2.80),   # 11: Align before Void 6
        (9.05, -2.80),   # 12: Leap Void 6 landing
        (7.85, -2.80),   # 13: Return 34cm tight-tread vertical wall
        (5.35, -2.80),   # 14: Leap Void 7 -> tunnel entry
        (3.60, -2.80),   # 15: Return 2.8m crouch tunnel
        (1.00, -2.80),   # 16: Leap Void 8 -> West deck
        (-0.85, -2.80),  # 17: West deck corner
        (-0.85, -1.40),  # 18: West turnaround
        (-0.15, 0.00),   # 19: Start alignment
    ],
    "staggered_tower": [
        (1.60, -0.08),   # 0: Staggered Step 1 (14.5cm, -Y)
        (2.40, 0.08),    # 1: Staggered Step 2 (29cm, +Y)
        (3.20, -0.08),   # 2: Staggered Step 3a (43.5cm, -Y)
        (4.05, 0.00),    # 3: Leap Mid-Tower Void -> Step 3b (43.5cm)
        (4.70, 0.08),    # 4: Staggered Step 4 (58cm, +Y)
        (5.50, 0.00),    # 5: Staggered Step 5 (72.5cm, centered align)
        (6.30, 0.00),    # 6: Staggered Step 6 (86.5cm, centered align)
        (7.35, 0.00),    # 7: Tower summit (1.00m sheer cliff plateau)
        (9.60, 0.00),    # 8: Sheer 1.00m drop -> extended flat landing deck
        (11.25, 0.00),   # 9: Leap Void T3 -> Stepping Stone 1
        (12.75, -0.35),  # 10: Leap Void T4 -> East deck
        (12.95, -2.80),  # 11: Return lane entry
        (11.10, -2.80),  # 12: Align before Void T5
        (10.02, -2.80),  # 13: Leap Void T5 -> apron
        (9.32, -2.72),   # 14: Return Step 1 (+Y, 13.5cm)
        (8.52, -2.88),   # 15: Return Step 2 (-Y, 27cm)
        (7.47, -2.80),   # 16: Return Step 3 (40.5cm sheer pyramid top)
        (5.20, -2.80),   # 17: Sheer 40.5cm drop -> flat return deck
        (1.90, -2.80),   # 18: Leap Void T7 -> West deck
        (-0.85, -2.80),  # 19: West deck corner
        (-0.85, -1.40),  # 20: West turnaround
        (-0.15, 0.00),   # 21: Align to start
    ],
    "full_gauntlet": [
        (1.60, 0.00),    # 0: Zone 1 - 13.5cm stair 1
        (2.40, 0.00),    # 1: Zone 1 - 27cm stair 2
        (3.45, 0.00),    # 2: Zone 1 - 40.5cm cliff plateau
        (5.95, 0.00),    # 3: Zone 2 - 14cm vault box
        (7.91, 0.00),    # 4: Zone 2 - 34cm tight-tread vertical climb wall
        (9.55, -0.62),   # 5: Zone 3 - Chicane pass wall 1 (-Y)
        (10.55, 0.62),   # 6: Zone 3 - Chicane swing +Y
        (11.55, 0.65),   # 7: Zone 3 - Clear wall 2
        (12.00, -0.75),  # 8: Zone 3 - Chicane exit
        (11.80, -2.80),  # 9: Enter return lane
        (9.55, -2.80),   # 10: Zone 4 - 3.2m crouch tunnel entry
        (7.60, -2.80),   # 11: Zone 4 - Tunnel midpoint
        (5.70, -2.80),   # 12: Zone 4 - Tunnel exit
        (3.70, -2.80),   # 13: Zone 5 - Asymmetric rubble
        (1.20, -2.80),   # 14: Zone 5 - mu=0.38 ice patch
        (-0.35, -2.80),  # 15: Ice exit
        (-1.05, -1.40),  # 16: West turnaround
        (-0.15, 0.00),   # 17: Align to start line
    ],
    "hurdle_tunnel": [
        (2.00, 0.00),    # 0: Solid 14cm vault box
        (4.11, 0.00),    # 1: 34cm taller-than-robot vertical wall
        (7.60, 0.00),    # 2: Long 3.2m crouch tunnel
        (10.90, 0.00),   # 3: Post-tunnel 14cm vault box 3
        (12.10, 0.00),   # 4: East turn entry
        (12.10, -2.80),  # 5: Return lane entry
        (8.70, -2.80),   # 6: Return 2.6m crouch tunnel
        (5.40, -2.80),   # 7: Return 14cm vault box 4
        (3.40, -2.80),   # 8: Return 14cm vault box 5
        (1.50, -2.80),   # 9: 1.8m crouch gate
        (-0.35, -2.80),  # 10: Gate exit
        (-1.05, -1.40),  # 11: West turnaround
        (-0.15, 0.00),   # 12: Align to start
    ],
}

COURSE_ZONES: Dict[str, Dict[str, Tuple[Tuple[float, float], float, int]]] = {
    "void_parkour": {
        "voids": ((0.10, 0.00), 0.0, 0),
        "stairs_wall": ((4.65, 0.00), 0.0, 3),
        "cliff_leap": ((8.70, 0.00), 0.0, 8),
        "ret_wall": ((10.00, -2.80), float(np.pi), 11),
        "tunnel": ((5.35, -2.80), float(np.pi), 15),
    },
    "staggered_tower": {
        "tower": ((0.10, 0.00), 0.0, 0),
        "summit": ((4.00, 0.00), 0.0, 4),
        "sheer_drop": ((7.10, 0.00), 0.0, 8),
        "stones": ((9.80, 0.00), 0.0, 9),
        "ret_pyramid": ((11.10, -2.80), float(np.pi), 12),
        "ret_voids": ((5.20, -2.80), float(np.pi), 18),
    },
    "full_gauntlet": {
        "stairs": ((0.25, 0.00), 0.0, 0),
        "hurdles": ((4.75, 0.00), 0.0, 3),
        "chicane": ((8.80, 0.00), 0.0, 5),
        "tunnel": ((10.10, -2.80), float(np.pi), 10),
        "ice_rubble": ((5.20, -2.80), float(np.pi), 13),
    },
    "hurdle_tunnel": {
        "hurdles": ((0.80, 0.00), 0.0, 0),
        "wall34": ((2.65, 0.00), 0.0, 1),
        "tunnel": ((5.20, 0.00), 0.0, 2),
        "ret_tunnel": ((10.90, -2.80), float(np.pi), 6),
        "gate": ((2.90, -2.80), float(np.pi), 9),
    },
}

COURSE_TRAIN_SPAWNS: Dict[str, List[Tuple[Tuple[float, float], float, int]]] = {
    "void_parkour": [
        ((0.10, 0.00), 0.0, 0),
        ((0.90, 0.00), 0.0, 0),
        ((2.20, 0.00), 0.0, 1),
        ((3.55, 0.00), 0.0, 2),
        ((4.70, 0.00), 0.0, 3),
        ((5.42, -0.08), 0.05, 4),
        ((6.22, 0.08), -0.04, 5),
        ((7.07, 0.00), 0.0, 6),
        ((7.72, -0.08), 0.0, 7),
        ((8.77, 0.00), 0.0, 8),
        ((9.05, 0.00), 0.0, 8),
        ((9.10, 0.00), 0.0, 8),
        ((10.10, 0.00), 0.0, 9),
        ((11.95, -0.50), -1.57, 10),
        ((11.55, -2.65), float(np.pi), 11),
        ((10.00, -2.80), float(np.pi), 12),
        ((9.00, -2.80), float(np.pi), 13),
        ((6.70, -2.80), float(np.pi), 14),
        ((5.30, -2.80), float(np.pi), 15),
        ((2.00, -2.80), float(np.pi), 16),
        ((0.55, -2.80), float(np.pi), 17),
        ((-0.80, -1.45), 1.57, 19),
    ],
    "staggered_tower": [
        ((0.10, 0.00), 0.0, 0),
        ((0.65, 0.00), 0.0, 0),
        ((1.60, -0.08), 0.05, 1),
        ((2.40, 0.08), -0.05, 2),
        ((3.20, -0.08), 0.04, 3),
        ((4.05, 0.00), 0.04, 4),
        ((4.70, 0.08), 0.0, 5),
        ((5.50, 0.00), 0.0, 6),
        ((6.30, 0.00), 0.0, 7),
        ((7.15, 0.00), 0.0, 8),
        ((7.55, 0.00), 0.0, 8),
        ((7.70, 0.00), 0.0, 8),
        ((9.60, 0.00), 0.0, 9),
        ((11.25, 0.12), 0.0, 10),
        ((12.95, -0.50), -1.57, 11),
        ((12.75, -2.65), float(np.pi), 12),
        ((11.10, -2.80), float(np.pi), 13),
        ((10.02, -2.80), float(np.pi), 14),
        ((7.47, -2.80), float(np.pi), 17),
        ((5.20, -2.80), float(np.pi), 18),
        ((1.10, -2.80), float(np.pi), 19),
        ((-0.80, -1.45), 1.57, 21),
    ],
    "full_gauntlet": [
        ((0.10, 0.00), 0.0, 0),
        ((0.65, 0.00), 0.0, 0),
        ((1.60, 0.00), 0.0, 1),
        ((2.40, 0.00), 0.0, 2),
        ((3.40, 0.00), 0.0, 3),
        ((3.75, 0.00), 0.0, 3),
        ((4.75, 0.00), 0.0, 3),
        ((6.60, 0.00), 0.0, 4),
        ((8.80, 0.00), 0.0, 5),
        ((9.65, -0.75), 0.55, 6),
        ((10.35, 0.78), 0.0, 7),
        ((11.85, 0.40), -1.55, 8),
        ((11.90, -1.45), -1.65, 9),
        ((11.30, -2.80), float(np.pi), 10),
        ((10.05, -2.80), float(np.pi), 10),
        ((5.30, -2.80), float(np.pi), 13),
        ((2.20, -2.80), float(np.pi), 14),
        ((-0.45, -2.65), 2.55, 16),
        ((-0.95, -1.35), 1.45, 17),
    ],
    "hurdle_tunnel": [
        ((0.10, 0.00), 0.0, 0),
        ((0.80, 0.00), 0.0, 0),
        ((2.75, 0.00), 0.0, 1),
        ((5.05, 0.00), 0.0, 2),
        ((5.40, 0.00), 0.0, 2),
        ((9.75, 0.00), 0.0, 3),
        ((12.00, -0.60), -1.57, 5),
        ((11.45, -2.80), float(np.pi), 6),
        ((10.50, -2.80), float(np.pi), 6),
        ((6.60, -2.80), float(np.pi), 7),
        ((4.30, -2.80), float(np.pi), 8),
        ((2.75, -2.80), float(np.pi), 9),
        ((-0.45, -2.65), 2.55, 11),
        ((-0.95, -1.35), 1.45, 12),
    ],
}

# Joint order: FL (hip, thigh, calf), FR (...), RL (...), RR (...)
Q_DEFAULT = np.array([0.0, 0.75, -1.50] * 4, dtype=np.float32)
LEG_SITES = ("FL_foot_site", "FR_foot_site", "RL_foot_site", "RR_foot_site")
TOUCH_SENSORS = ("FL_touch", "FR_touch", "RL_touch", "RR_touch")

_TERRAIN_DX = (-0.28, -0.10, 0.08, 0.26, 0.46, 0.72, 1.05)
_TERRAIN_DY = (-0.28, 0.0, 0.28)
_OVERHEAD_DX = (-0.36, -0.04, 0.30, 0.72)
_LIDAR_9_ANGLES = np.linspace(-np.radians(80.0), np.radians(80.0), 9, dtype=np.float64)


def _quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D world vector into body frame given MuJoCo quaternion (w, x, y, z)."""
    q_w = quat[0]
    q_vec = quat[1:4]
    a = vec * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, vec) * (2.0 * q_w)
    c = q_vec * (2.0 * float(np.dot(q_vec, vec)))
    return (a - b + c).astype(np.float32)


class MuJoCoQuadrupedEnv(gym.Env):
    """3D 12-DoF Perceptive Parkour Quadruped Environment (50 Hz RL / 200 Hz MuJoCo).

    Observations (`91-dim`):
      - Proprioception (`55-dim`): gravity(3), linvel(3), angvel(3), track_guidance(3), gait_phase(2), q(12), qd(12), prev_action(17)
      - Exteroceptive Raycast & Height-Map Suite (`36-dim`, zeroed when `blind_mode=True`):
        - 21 downward terrain elevation & void probes (`3x7` body-span + lookahead grid: `dy=[-0.28,0,0.28]`, `dx=[-0.28..1.05m]`)
        - 6 overhead ceiling clearance probes (4 upward + 2 overhang-disambiguated forward)
        - 9 horizontal obstacle LiDAR rays (`[-80°, +80°]`)
    Actions (`17-dim` continuous PMTG):
      - `act[0:12]`: joint residuals added to open-loop PMTG prior (`±0.60 rad`)
      - `act[12]`: learned body height (`0.190 m` crouch <-> `0.345 m` stand)
      - `act[13]`: learned front foot swing clearance (`0.045 m` <-> `0.215 m`)
      - `act[14]`: learned steering yaw rate (`±1.60 rad/s`)
      - `act[15]`: learned forward speed (`0.25` <-> `1.20 m/s`)
      - `act[16]`: learned rear foot swing clearance (`0.050 m` <-> `0.230 m` clears step edges)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: Optional[str] = None,
        course: str = "void_parkour",
        blind_mode: bool = False,
        domain_randomization: bool = True,
        friction_range: Tuple[float, float] = (0.35, 1.40),
        payload_range: Tuple[float, float] = (-0.8, 2.5),
        kp_scale_range: Tuple[float, float] = (0.80, 1.20),
        random_pushes: bool = True,
        push_interval_steps: Tuple[int, int] = (85, 170),
        push_force_range: Tuple[float, float] = (45.0, 80.0),
        max_steps: int = 450,
        action_scale: float = 0.46,
        use_cpg_prior: bool = True,
        gait_freq: float = 2.5,
        terminate_off_track: bool = False,
        terminate_on_stall: bool = False,
        render_width: int = 640,
        render_height: int = 480,
    ):
        super().__init__()
        self.course = course if course in COURSE_FILES else "void_parkour"
        self.xml_path = xml_path if xml_path is not None else COURSE_FILES[self.course]
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.blind_mode = bool(blind_mode)
        self.domain_randomization = domain_randomization
        self.friction_range = friction_range
        self.payload_range = payload_range
        self.kp_scale_range = kp_scale_range
        self.random_pushes = random_pushes
        self.push_interval_steps = push_interval_steps
        self.push_force_range = push_force_range
        self.max_steps = max_steps
        self.action_scale = action_scale
        self.use_cpg_prior = use_cpg_prior
        self.gait_freq = float(gait_freq)
        self.terminate_off_track = bool(terminate_off_track)
        self.terminate_on_stall = bool(terminate_on_stall)
        self.n_substeps = 4
        self.dt = float(self.model.opt.timestep) * self.n_substeps

        self.render_width = render_width
        self.render_height = render_height
        self._renderer: Optional[mujoco.Renderer] = None

        # Lookup model IDs once
        self.trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.payload_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_payload")
        self.foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        ]
        self.touch_sensor_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, s) for s in TOUCH_SENSORS
        ]
        self._group2_geom_ids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_group[gid]) == 2
        }
        self._trunk_core_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_core")
        self._group0_geom_ids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_group[gid]) == 0
        }
        self._leg_nonfoot_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_{part}")
            for leg in ("FL", "FR", "RL", "RR")
            for part in ("hip_geom", "thigh_geom", "calf_geom")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_{part}") >= 0
        }
        self._trunk_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("trunk_core", "trunk_lidar", "trunk_payload")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0
        }
        self._roof_geom_ids = {
            gid
            for gid in range(self.model.ngeom)
            if "roof" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
        }
        robot_gids = self._leg_nonfoot_ids | self._trunk_geom_ids | {gid for gid in self.foot_geom_ids if gid >= 0}
        self._terrain_geom_ids = [
            gid
            for gid in range(self.model.ngeom)
            if gid not in robot_gids
            and (int(self.model.geom_contype[gid]) & 1) != 0
            and "ice" not in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
        ]

        # Cache climbable geoms and retractable void bridges for dynamic terrain-height curriculum
        climb_prefixes = (
            "stair_", "terrace_", "step_", "ret_step_", "hurdle_", "ret_hurdle_", "ht_hurdle_", "ret_super_", "rubble_"
        )
        self._curriculum_geoms: List[Tuple[int, float, float]] = []
        self._cliff_lips: List[Tuple[int, int]] = []
        self._gap_fill_geoms: List[Tuple[int, float, float, float, int]] = []
        cliff_top_map = {
            "cliff_lip": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "stair_cliff_top"),
            "cliff_lip_1": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "stair_cliff_top"),
            "cliff_lip_2": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrace_cliff_top"),
            "cliff_lip_vp": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "step_4_top"),
            "cliff_lip_t1": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "step_t7_top"),
        }
        gap_pair_map = {
            "gap_fill_4": "step_2a",
            "gap_fill_t1": "step_t3a_wall",
        }
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(climb_prefixes):
                self._curriculum_geoms.append(
                    (gid, float(self.model.geom_pos[gid, 2]), float(self.model.geom_size[gid, 2]))
                )
            elif gname in cliff_top_map and cliff_top_map[gname] >= 0:
                self._cliff_lips.append((gid, int(cliff_top_map[gname])))
            elif gname.startswith("gap_fill_"):
                pname = gap_pair_map.get(gname, "")
                pgid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, pname) if pname else -1
                self._gap_fill_geoms.append(
                    (
                        gid,
                        float(self.model.geom_size[gid, 0]),
                        float(self.model.geom_pos[gid, 2]),
                        float(self.model.geom_size[gid, 2]),
                        int(pgid),
                    )
                )
        self.curriculum_scale: float = 1.0

        self.base_trunk_mass = float(self.model.body_mass[self.trunk_body_id])
        self.base_trunk_inertia = self.model.body_inertia[self.trunk_body_id].copy()

        # Nominal PD gains (68 / 2.60 with +-65 N*m actuators for vertical climbing & 1m drop absorption)
        self.base_kp = 68.0
        self.base_kd = 2.60
        self.kp_scale = np.ones(12, dtype=np.float32)
        self.kd_scale = np.ones(12, dtype=np.float32)

        # Observations & actions (17-dim PMTG + 91-dim 3x7 Body-Span Grid + Ray Perception)
        self.obs_dim = 91
        self.privileged_obs_dim = 100
        self.action_dim = 17
        self.observation_space = spaces.Box(low=-20.0, high=20.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)

        # Reusable raycast scratch arrays
        self._gmask0 = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._gmask2 = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        self._vopt = mujoco.MjvOption()
        self._vopt.geomgroup[3] = 1
        self._ray_gid = np.empty(1, dtype=np.int32)
        self._ray_dn = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._ray_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Runtime state
        self.waypoints: List[Tuple[float, float]] = list(COURSE_WAYPOINTS[self.course])
        self._wp_idx: int = 0
        self.step_count = 0
        self.gait_phase = 0.0
        self.gait_bound: float = 0.0
        self.command = np.array([0.65, 0.0, 0.0], dtype=np.float32)
        self.target_height: float = 0.310
        self.step_lift: float = 0.115
        self.rear_step_lift: float = 0.125
        self.prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.prev_prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.filtered_joint_act = np.zeros(12, dtype=np.float32)
        self.prev_qd = np.zeros(12, dtype=np.float32)
        self._pancake_steps: int = 0
        self._air_drop_peak_dz: float = 0.0
        self._pending_drop_land: float = 0.0
        self._post_land_steps: int = 0
        self.current_friction = 1.15
        self.current_payload = 0.0
        self.active_kick_force = np.zeros(3, dtype=np.float32)
        self.kick_steps_remaining = 0
        self.next_push_step = 999999
        self.manual_override: bool = False
        self.fixed_command: Optional[np.ndarray] = None
        self.fixed_height: Optional[float] = None
        self.last_torques = np.zeros(12, dtype=np.float32)
        self.camera_mode: str = "chase"  # "chase" | "side" | "overhead"
        self.active_policy_label: str = "Perceptive Parkour PPO"
        self.nav_mode_label: str = "End-to-End Perceptive RL"
        self.nav_state_label: str = "RL: TROTTING"
        self.wiped_out: bool = False
        self.died_in_void: bool = False
        self.stalled: bool = False
        self._stall_ref_pos = np.zeros(2, dtype=np.float32)
        self._stall_steps: int = 0
        self._last_valid_ground_z: float = 0.0
        self._prev_valid_ground: float = 0.0
        self._signed_progress_m: float = 0.0
        self._best_progress_m: float = 0.0
        self.progress_m: float = 0.0
        self.last_lidar_angles = np.linspace(-np.radians(85.0), np.radians(85.0), 17, dtype=np.float32)
        self.last_lidar_ranges = np.full(17, 3.5, dtype=np.float32)
        self.last_terrain_profile = np.zeros(len(_TERRAIN_DX), dtype=np.float32)
        self.last_terrain_grid = np.zeros((len(_TERRAIN_DY), len(_TERRAIN_DX)), dtype=np.float32)
        self.last_overhead_min: float = 2.0

        # Ensure scale=1.0 drops all retractable void bridges on startup
        self.set_curriculum_scale(1.0)

    def set_curriculum_scale(self, scale: float) -> None:
        """Dynamically scale climbable step heights & retract void bridges in-place [0.35, 1.00]."""
        s = float(np.clip(scale, 0.25, 1.05))
        self.curriculum_scale = s
        for gid, base_pz, base_hz in self._curriculum_geoms:
            base_bottom = base_pz - base_hz
            base_top = base_pz + base_hz
            new_top = base_top * s if base_top > 0.0 else base_top
            new_hz = max(0.004, (new_top - base_bottom) * 0.5)
            self.model.geom_size[gid, 2] = new_hz
            self.model.geom_pos[gid, 2] = base_bottom + new_hz
        for lip_gid, top_gid in self._cliff_lips:
            top_z = float(self.model.geom_pos[top_gid, 2]) + float(self.model.geom_size[top_gid, 2])
            self.model.geom_pos[lip_gid, 2] = top_z + 0.0005
        for gid, base_sx, base_pz, base_hz, pair_gid in self._gap_fill_geoms:
            if s >= 0.92:
                self.model.geom_pos[gid, 2] = -10.0
                self.model.geom_contype[gid] = 0
                self.model.geom_rgba[gid, 3] = 0.0
            else:
                target_top = base_pz + base_hz
                if pair_gid >= 0:
                    target_top = float(self.model.geom_pos[pair_gid, 2]) + float(self.model.geom_size[pair_gid, 2])
                frac = max(0.05, 1.0 - max(0.0, s - 0.35) / 0.57)
                self.model.geom_contype[gid] = 1
                self.model.geom_rgba[gid, 3] = 0.65
                self.model.geom_pos[gid, 2] = target_top - base_hz
                self.model.geom_size[gid, 0] = base_sx * frac
        mujoco.mj_forward(self.model, self.data)

    def _schedule_next_push(self) -> None:
        if self.random_pushes:
            lo, hi = self.push_interval_steps
            self.next_push_step = self.step_count + int(self.np_random.integers(lo, hi + 1))
        else:
            self.next_push_step = 999999

    def set_command(
        self,
        vx: float,
        vy: float = 0.0,
        yaw_rate: float = 0.0,
        target_height: Optional[float] = None,
        manual: bool = False,
    ) -> None:
        """Override target velocity command & posture height (used for teleop or CPG baseline)."""
        cmd = np.array(
            [np.clip(vx, -1.0, 1.5), np.clip(vy, -0.7, 0.7), np.clip(yaw_rate, -1.5, 1.5)],
            dtype=np.float32,
        )
        self.manual_override = bool(manual)
        self.fixed_command = cmd
        self.command = cmd.copy()
        if target_height is not None:
            th = float(np.clip(target_height, 0.185, 0.325))
            self.fixed_height = th
            self.target_height = th

    def set_physics_params(self, friction: Optional[float] = None, payload_mass: Optional[float] = None) -> None:
        """Update ground friction and trunk payload mass dynamically."""
        if friction is not None:
            mu = float(np.clip(friction, 0.2, 2.0))
            self.current_friction = mu
            if self.floor_geom_id >= 0:
                self.model.geom_friction[self.floor_geom_id, 0] = mu
            for tid in self._terrain_geom_ids:
                self.model.geom_friction[tid, 0] = mu
            for fid in self.foot_geom_ids:
                if fid >= 0:
                    self.model.geom_friction[fid, 0] = mu
        if payload_mass is not None:
            dm = float(np.clip(payload_mass, -1.5, 4.0))
            self.current_payload = dm
            new_mass = max(4.5, self.base_trunk_mass + dm)
            scale = new_mass / self.base_trunk_mass
            self.model.body_mass[self.trunk_body_id] = new_mass
            self.model.body_inertia[self.trunk_body_id] = self.base_trunk_inertia * scale
            if self.payload_geom_id >= 0:
                alpha = float(np.clip(0.25 + max(0.0, dm) * 0.25, 0.15, 1.0))
                self.model.geom_rgba[self.payload_geom_id, 3] = alpha

    def apply_external_kick(self, force_xy: Tuple[float, float], duration_steps: int = 8) -> None:
        """Apply a temporary 3D push impulse (in Newtons) to the trunk over `duration_steps` (50 Hz)."""
        self.active_kick_force = np.array([float(force_xy[0]), float(force_xy[1]), 0.0], dtype=np.float32)
        self.kick_steps_remaining = max(1, int(duration_steps))

    def _ground_z_at(self, x: float, y: float) -> float:
        pnt = np.array([float(x), float(y), 3.0], dtype=np.float64)
        dist = float(mujoco.mj_ray(self.model, self.data, pnt, self._ray_dn, self._gmask0, 1, -1, self._ray_gid))
        return float(3.0 - dist) if dist >= 0.0 else -2.5

    def _nearest_wp_idx(self, x: float, y: float, yaw: float) -> int:
        best_i = 0
        best_score = 1e9
        fwd = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
        n = len(self.waypoints)
        for i in range(n):
            wx, wy = self.waypoints[i]
            px, py = self.waypoints[(i - 1) % n]
            dx, dy = wx - x, wy - y
            d = float(np.hypot(dx, dy))
            seg_len = max(1e-4, float(np.hypot(wx - px, wy - py)))
            align = float(((wx - px) * fwd[0] + (wy - py) * fwd[1]) / seg_len)
            score = d - 1.2 * align
            if score < best_score:
                best_score = score
                best_i = i
        return best_i

    def _track_guidance(self) -> Tuple[np.ndarray, float, np.ndarray, int]:
        """Compute body-frame track tangent direction, cross-track offset, and world tangent."""
        pos_x, pos_y = float(self.data.qpos[0]), float(self.data.qpos[1])
        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))

        n_wps = len(self.waypoints)
        wx, wy = self.waypoints[self._wp_idx]
        if float(np.hypot(wx - pos_x, wy - pos_y)) < 0.50:
            self._wp_idx = (self._wp_idx + 1) % n_wps
            wx, wy = self.waypoints[self._wp_idx]

        ax, ay = self.waypoints[(self._wp_idx - 1) % n_wps]
        seg_x, seg_y = wx - ax, wy - ay
        seg_len = max(1e-4, float(np.hypot(seg_x, seg_y)))
        tx, ty = seg_x / seg_len, seg_y / seg_len
        nx, ny = -ty, tx
        rx, ry = pos_x - ax, pos_y - ay
        s_proj = float(rx * tx + ry * ty)
        e_ct = float(rx * nx + ry * ny)

        # If robot has already passed the end of segment along tangent AND is near the segment, advance waypoint
        if s_proj > seg_len + 0.18 and abs(e_ct) < 0.85:
            self._wp_idx = (self._wp_idx + 1) % n_wps
            wx, wy = self.waypoints[self._wp_idx]
            ax, ay = self.waypoints[(self._wp_idx - 1) % n_wps]
            seg_x, seg_y = wx - ax, wy - ay
            seg_len = max(1e-4, float(np.hypot(seg_x, seg_y)))
            tx, ty = seg_x / seg_len, seg_y / seg_len
            nx, ny = -ty, tx
            rx, ry = pos_x - ax, pos_y - ay
            s_proj = float(rx * tx + ry * ty)
            e_ct = float(rx * nx + ry * ny)

        s_look = min(seg_len + 0.2, max(0.0, s_proj) + 0.85)
        lx, ly = ax + s_look * tx, ay + s_look * ty
        dx, dy = lx - pos_x, ly - pos_y
        dn = max(1e-4, float(np.hypot(dx, dy)))
        gx_w, gy_w = dx / dn, dy / dn

        cy, sy = np.cos(yaw), np.sin(yaw)
        goal_body = np.array([gx_w * cy + gy_w * sy, -gx_w * sy + gy_w * cy], dtype=np.float32)
        tangent_w = np.array([tx, ty], dtype=np.float32)
        return goal_body, float(e_ct), tangent_w, int(self._wp_idx)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        self.data.qpos[7:19] = Q_DEFAULT + self.np_random.uniform(-0.03, 0.03, size=12)
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        options = options or {}
        if options.get("target_height") is not None:
            self.target_height = float(np.clip(options["target_height"], 0.185, 0.345))
            self.fixed_height = self.target_height
        else:
            self.target_height = 0.290
            self.fixed_height = None
        self.step_lift = 0.115
        self.rear_step_lift = 0.125
        self.manual_override = bool(options.get("manual", False))
        self.fixed_command = None

        spawn_wp = options.get("wp_idx")
        self.last_spawn_idx = 0
        if self.domain_randomization and not options.get("nominal", False):
            mu = float(self.np_random.uniform(*self.friction_range))
            dm = float(self.np_random.uniform(*self.payload_range))
            self.kp_scale = self.np_random.uniform(*self.kp_scale_range, size=12).astype(np.float32)
            self.kd_scale = self.np_random.uniform(0.85, 1.15, size=12).astype(np.float32)
            if options.get("spawn_xy") is None:
                spawns = COURSE_TRAIN_SPAWNS[self.course]
                req_idx = options.get("spawn_idx")
                choice = int(req_idx) % len(spawns) if req_idx is not None else int(self.np_random.integers(0, len(spawns)))
                self.last_spawn_idx = choice
                (sx, sy), syaw, wp_i = spawns[choice]
                straight_safe = (abs(sy) < 0.25 and sx < 8.0) or (sy < -2.4 and sx > 0.2)
                jx = 0.14 if straight_safe else 0.08
                sx += float(self.np_random.uniform(-jx, jx))
                sy += float(self.np_random.uniform(-0.10, 0.10))
                syaw += float(self.np_random.uniform(-0.16, 0.16))
                self.data.qpos[0] = sx
                self.data.qpos[1] = sy
                self.data.qpos[3:7] = [np.cos(0.5 * syaw), 0.0, 0.0, np.sin(0.5 * syaw)]
                spawn_wp = wp_i
        else:
            mu = float(options.get("friction", 1.15))
            dm = float(options.get("payload", 0.0))
            kp_s = float(options.get("kp_scale", 1.0))
            self.kp_scale = np.full(12, kp_s, dtype=np.float32)
            self.kd_scale = np.ones(12, dtype=np.float32)

        if options.get("spawn_xy") is not None:
            sxy = options["spawn_xy"]
            self.data.qpos[0] = float(sxy[0])
            self.data.qpos[1] = float(sxy[1])
        if options.get("spawn_yaw") is not None:
            syaw = float(options["spawn_yaw"])
            self.data.qpos[3:7] = [np.cos(0.5 * syaw), 0.0, 0.0, np.sin(0.5 * syaw)]

        self.set_physics_params(friction=mu, payload_mass=dm)
        # Forward once so ground ray queries exact surface under spawn pose
        mujoco.mj_forward(self.model, self.data)
        ground_spawn = self._ground_z_at(float(self.data.qpos[0]), float(self.data.qpos[1]))
        if ground_spawn < -0.5:
            ground_spawn = 0.0
        self.data.qpos[2] = ground_spawn + 0.329
        mujoco.mj_forward(self.model, self.data)

        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw_now = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        if spawn_wp is not None:
            self._wp_idx = int(spawn_wp) % len(self.waypoints)
        elif options.get("spawn_xy") is not None:
            self._wp_idx = self._nearest_wp_idx(float(self.data.qpos[0]), float(self.data.qpos[1]), yaw_now)
        else:
            self._wp_idx = 0

        self.step_count = 0
        self._signed_progress_m = 0.0
        self._best_progress_m = 0.0
        self.progress_m = 0.0
        self.gait_phase = float(self.np_random.uniform(0.0, 1.0)) if options.get("nominal") is None else 0.0
        self.gait_bound = 0.0
        self.prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.prev_prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.filtered_joint_act = np.zeros(12, dtype=np.float32)
        self.prev_qd = np.zeros(12, dtype=np.float32)
        self._pancake_steps = 0
        self._air_drop_peak_dz = 0.0
        self._pending_drop_land = 0.0
        self._post_land_steps = 0
        self.last_torques = np.zeros(12, dtype=np.float32)
        self.active_kick_force = np.zeros(3, dtype=np.float32)
        self.kick_steps_remaining = 0
        self.wiped_out = False
        self.died_in_void = False
        self.stalled = False
        self._last_valid_ground_z = float(ground_spawn)
        self._prev_valid_ground = float(ground_spawn)
        self._stall_ref_pos = self.data.qpos[0:2].astype(np.float32).copy()
        self._stall_steps = 0
        self.nav_state_label = "RL: TROTTING"
        self.command = np.array([0.65, 0.0, 0.0], dtype=np.float32)
        self._schedule_next_push()

        obs = self._get_obs()
        info = self._get_info(obs)
        return obs, info

    def _cpg_reference(self) -> np.ndarray:
        """Open-loop trotting gait with vertical-plant C1 swing, wider stance, & independent rear clearance."""
        if not self.use_cpg_prior:
            return Q_DEFAULT.copy()
        vx, vy, yaw = float(self.command[0]), float(self.command[1]), float(self.command[2])
        speed = float(np.hypot(vx, vy) + 0.3 * abs(yaw))
        base_h = float(np.clip(self.target_height, 0.185, 0.320))
        ref = Q_DEFAULT.copy()
        if speed < 0.04 and abs(base_h - 0.295) < 0.02:
            return ref

        phases = (
            self.gait_phase,
            (self.gait_phase + 0.5) % 1.0,
            (self.gait_phase + 0.5) % 1.0,
            self.gait_phase,
        )
        stride_scale = float(np.interp(base_h, [0.190, 0.265], [0.62, 1.00]))
        step_x = float(np.clip(0.185 * vx * stride_scale, -0.13, 0.245)) if speed >= 0.04 else 0.0
        step_y = float(np.clip(0.07 * vy * stride_scale, -0.07, 0.07)) if speed >= 0.04 else 0.0
        turn_y = float(np.clip(0.065 * yaw, -0.095, 0.095)) if speed >= 0.04 else 0.0
        max_lift_for_h = float(np.interp(base_h, [0.185, 0.245], [0.055, 0.225]))
        front_lift = float(np.clip(self.step_lift, 0.045, max_lift_for_h)) if speed >= 0.04 else 0.0
        rear_lift = float(np.clip(self.rear_step_lift, 0.050, max_lift_for_h + 0.015)) if speed >= 0.04 else 0.0
        l1 = 0.21

        for leg_idx, ph in enumerate(phases):
            base = 3 * leg_idx
            leg_lift = front_lift if leg_idx < 2 else rear_lift
            is_left = leg_idx in (0, 2)
            if ph < 0.5:
                u = ph / 0.5
                # Vertical-plant C1 swing: rise [0..0.24], sweep forward at full height [0.20..0.70], plant straight down [0.72..1.00]
                if u < 0.24:
                    t = u / 0.24
                    lift = leg_lift * (0.5 - 0.5 * float(np.cos(np.pi * t)))
                elif u < 0.72:
                    lift = leg_lift
                else:
                    t = (u - 0.72) / 0.28
                    lift = leg_lift * (0.5 + 0.5 * float(np.cos(np.pi * t)))
                u_sw = float(np.clip((u - 0.24) / 0.48, 0.0, 1.0))
                sweep = -1.0 + 2.0 * (0.5 - 0.5 * float(np.cos(np.pi * u_sw)))
            else:
                lift = 0.0
                u = (ph - 0.5) / 0.5
                sweep = 1.0 - 2.0 * u
            yaw_sign = 1.0 if leg_idx < 2 else -1.0

            px = step_x * sweep - 0.014
            py = (0.036 if is_left else -0.036) + (step_y + yaw_sign * turn_y) * sweep
            pz = -base_h + lift

            dist_yz = float(np.hypot(py, -pz))
            reach = float(np.clip(np.sqrt(px * px + dist_yz * dist_yz), 0.098, 0.402))
            cos_k = float(np.clip(reach / (2.0 * l1), 0.10, 0.995))

            hip_target = float(np.arctan2(py, max(0.06, -pz)))
            calf_target = -2.0 * float(np.arccos(cos_k))
            thigh_target = -0.5 * calf_target - float(np.arctan2(px, max(0.06, dist_yz)))

            ref[base] = hip_target
            ref[base + 1] = thigh_target
            ref[base + 2] = calf_target
        return ref

    def _body_velocities(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (gravity_body, linvel_body, angvel_body)."""
        quat = self.data.qpos[3:7].copy()
        world_g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        grav_body = _quat_rotate_inverse(quat, world_g)
        linvel_body = _quat_rotate_inverse(quat, self.data.qvel[0:3].astype(np.float32))
        angvel_body = self.data.qvel[3:6].astype(np.float32)
        return grav_body, linvel_body, angvel_body

    def _foot_contacts(self) -> np.ndarray:
        contacts = np.zeros(4, dtype=np.float32)
        for i, sid in enumerate(self.touch_sensor_ids):
            if sid >= 0:
                adr = self.model.sensor_adr[sid]
                contacts[i] = 1.0 if float(self.data.sensordata[adr]) > 1.0 else 0.0
        return contacts

    def scan_perception(self) -> np.ndarray:
        """Cast 36 real MuJoCo mj_ray probes: 3x7 body-span terrain/void grid + 6 overhead + 9 wall LiDAR."""
        trunk_pos = self.data.qpos[0:3]
        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        lx, ly = -sy, cy

        raw_gz = self._ground_z_at(float(trunk_pos[0]), float(trunk_pos[1]))
        ground_z = raw_gz if raw_gz > -0.5 else self._last_valid_ground_z

        # 1. 3x7 Terrain Elevation & Open-Void Grid (21 downward probes: solid cliff dz in [-1.25, +1.25], open void = -2.0)
        top_z = max(float(trunk_pos[2]) + 1.00, 2.50)
        terr_norm = np.empty(len(_TERRAIN_DY) * len(_TERRAIN_DX), dtype=np.float32)
        terr_grid = np.empty((len(_TERRAIN_DY), len(_TERRAIN_DX)), dtype=np.float32)
        k = 0
        for yi, dy in enumerate(_TERRAIN_DY):
            for xi, dx in enumerate(_TERRAIN_DX):
                pnt = np.array(
                    [float(trunk_pos[0]) + dx * cy + dy * lx, float(trunk_pos[1]) + dx * sy + dy * ly, top_z],
                    dtype=np.float64,
                )
                d = float(mujoco.mj_ray(self.model, self.data, pnt, self._ray_dn, self._gmask0, 1, -1, self._ray_gid))
                if d >= 0.0:
                    hz = top_z - d
                    dz = float(hz - ground_z)
                    terr_grid[yi, xi] = dz
                    terr_norm[k] = float(np.clip(dz * 1.0, -1.25, 1.25))
                else:
                    terr_grid[yi, xi] = -2.0
                    terr_norm[k] = -2.0
                k += 1
        self.last_terrain_grid = terr_grid
        self.last_terrain_profile = terr_grid[1].copy()

        # 2. Overhead Clearance Scan (4 upward rays + 2 forward overhang rays)
        ov_feats = np.empty(6, dtype=np.float32)
        up_start_z = ground_z + 0.14
        min_ov_m = 2.0
        for idx, dx in enumerate(_OVERHEAD_DX):
            pnt = np.array(
                [float(trunk_pos[0]) + dx * cy, float(trunk_pos[1]) + dx * sy, up_start_z],
                dtype=np.float64,
            )
            d = float(mujoco.mj_ray(self.model, self.data, pnt, self._ray_up, self._gmask2, 1, -1, self._ray_gid))
            if d >= 0.0:
                clear = float(up_start_z + d - ground_z)
                min_ov_m = min(min_ov_m, clear)
            else:
                clear = 0.80
            ov_feats[idx] = float(np.clip(clear / 0.80, 0.0, 1.0))

        ox = float(trunk_pos[0]) + 0.165 * cy
        oy = float(trunk_pos[1]) + 0.165 * sy
        ov_fwd_z = ground_z + 0.295
        ov_low_z = ground_z + 0.160
        for j, deg in enumerate((-8.0, 8.0)):
            ang = yaw + float(np.radians(deg))
            vec = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
            pnt_hi = np.array([ox, oy, ov_fwd_z], dtype=np.float64)
            d_hi = float(mujoco.mj_ray(self.model, self.data, pnt_hi, vec, self._gmask2, 1, -1, self._ray_gid))
            if d_hi >= 0.0:
                pnt_lo = np.array([ox, oy, ov_low_z], dtype=np.float64)
                d_lo = float(mujoco.mj_ray(self.model, self.data, pnt_lo, vec, self._gmask2, 1, -1, self._ray_gid))
                # Overhang only if open space underneath (tunnel roof); solid walls hit low too
                is_overhang = (d_lo < 0.0) or (d_lo > d_hi + 0.25)
                if is_overhang:
                    rng = float(np.clip(d_hi, 0.0, 1.80))
                    min_ov_m = min(min_ov_m, rng)
                else:
                    rng = 1.80
            else:
                rng = 1.80
            ov_feats[4 + j] = rng / 1.80
        self.last_overhead_min = float(min_ov_m)

        # 3. Horizontal Obstacle LiDAR (9 rays spanning [-80, +80] deg)
        lidar_z = max(0.16, ground_z + 0.18)
        lidar_pnt = np.array([ox, oy, lidar_z], dtype=np.float64)
        lidar_feats = np.empty(9, dtype=np.float32)
        for idx, rel in enumerate(_LIDAR_9_ANGLES):
            ang = yaw + float(rel)
            vec = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
            d = float(mujoco.mj_ray(self.model, self.data, lidar_pnt, vec, self._gmask2, 1, -1, self._ray_gid))
            rng = float(np.clip(d, 0.0, 3.0)) if d >= 0.0 else 3.0
            lidar_feats[idx] = rng / 3.0

        return np.concatenate([terr_norm, ov_feats, lidar_feats]).astype(np.float32)

    def scan_lidar(
        self,
        n_rays: int = 17,
        fov_deg: float = 170.0,
        max_range: float = 3.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cast horizontal planar MuJoCo rays at body/leg height against group-2 obstacles."""
        trunk_pos = self.data.qpos[0:3]
        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))

        pnt = np.array(
            [
                float(trunk_pos[0]) + 0.165 * np.cos(yaw),
                float(trunk_pos[1]) + 0.165 * np.sin(yaw),
                max(0.14, float(trunk_pos[2]) - 0.10),
            ],
            dtype=np.float64,
        )
        half_fov = np.radians(fov_deg * 0.5)
        angles = np.linspace(-half_fov, half_fov, int(n_rays), dtype=np.float32)
        ranges = np.empty(int(n_rays), dtype=np.float32)

        for idx, rel_ang in enumerate(angles):
            world_ang = yaw + float(rel_ang)
            vec = np.array([np.cos(world_ang), np.sin(world_ang), 0.0], dtype=np.float64)
            dist = float(mujoco.mj_ray(self.model, self.data, pnt, vec, self._gmask2, 1, -1, self._ray_gid))
            ranges[idx] = float(np.clip(dist, 0.0, max_range)) if dist >= 0.0 else float(max_range)

        self.last_lidar_angles = angles
        self.last_lidar_ranges = ranges
        return angles.copy(), ranges.copy()

    def scan_overhead(self, max_range: float = 2.0) -> Tuple[float, float]:
        """Cast forward overhead-clearance rays + upward ray against group-2 overhangs."""
        trunk_pos = self.data.qpos[0:3]
        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))

        fwd_min = float(max_range)
        ox = float(trunk_pos[0]) + 0.165 * np.cos(yaw)
        oy = float(trunk_pos[1]) + 0.165 * np.sin(yaw)

        for scan_z in (0.308, 0.320):
            pnt = np.array([ox, oy, scan_z], dtype=np.float64)
            for deg in (-10.0, 0.0, 10.0):
                ang = yaw + np.radians(deg)
                vec = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
                dist = float(mujoco.mj_ray(self.model, self.data, pnt, vec, self._gmask2, 1, -1, self._ray_gid))
                if dist >= 0.0:
                    fwd_min = min(fwd_min, dist)

        up_min = float(max_range)
        for dx_off in (-0.12, 0.0, 0.12):
            up_pnt = np.array(
                [
                    float(trunk_pos[0]) + dx_off * np.cos(yaw),
                    float(trunk_pos[1]) + dx_off * np.sin(yaw),
                    float(trunk_pos[2]) + 0.05,
                ],
                dtype=np.float64,
            )
            dist_up = float(mujoco.mj_ray(self.model, self.data, up_pnt, self._ray_up, self._gmask2, 1, -1, self._ray_gid))
            if dist_up >= 0.0:
                up_min = min(up_min, dist_up)

        return float(fwd_min), float(up_min)

    def _get_obs(self) -> np.ndarray:
        grav_body, linvel_body, angvel_body = self._body_velocities()
        goal_body, e_ct, _, _ = self._track_guidance()
        q = self.data.qpos[7:19].astype(np.float32) - Q_DEFAULT
        qd = self.data.qvel[6:18].astype(np.float32) * 0.1
        phase_feat = np.array(
            [np.sin(2.0 * np.pi * self.gait_phase), np.cos(2.0 * np.pi * self.gait_phase)],
            dtype=np.float32,
        )
        track_feat = np.array(
            [goal_body[0], goal_body[1], float(np.clip(e_ct, -1.5, 1.5))],
            dtype=np.float32,
        )
        percept = self.scan_perception()
        if self.blind_mode:
            percept = np.zeros(36, dtype=np.float32)

        obs = np.concatenate(
            [
                grav_body,                 # 3
                linvel_body * 0.5,         # 3
                angvel_body * 0.25,        # 3
                track_feat,                # 3
                phase_feat,                # 2
                q,                         # 12
                qd,                        # 12
                self.prev_action,          # 17
                percept,                   # 36 -> total 91
            ]
        ).astype(np.float32)
        return obs

    def _get_privileged_obs(self, obs: np.ndarray) -> np.ndarray:
        contacts = self._foot_contacts()
        push_scaled = (self.active_kick_force if self.kick_steps_remaining > 0 else np.zeros(3, dtype=np.float32)) / 100.0
        priv = np.concatenate(
            [
                obs,
                np.array([(self.current_friction - 0.8) / 0.5, self.current_payload / 3.0], dtype=np.float32),
                push_scaled,
                contacts,
            ]
        ).astype(np.float32)
        return priv

    def _get_info(self, obs: np.ndarray) -> Dict[str, Any]:
        grav_body, linvel_body, angvel_body = self._body_velocities()
        contacts = self._foot_contacts()
        return {
            "privileged_obs": self._get_privileged_obs(obs),
            "trunk_height": float(self.data.qpos[2]),
            "trunk_pos": self.data.qpos[0:3].copy(),
            "linvel_body": linvel_body.copy(),
            "angvel_body": angvel_body.copy(),
            "gravity_body": grav_body.copy(),
            "command": self.command.copy(),
            "friction": float(self.current_friction),
            "payload": float(self.current_payload),
            "kick_force": (self.active_kick_force.copy() if self.kick_steps_remaining > 0 else np.zeros(3, dtype=np.float32)),
            "contacts": contacts.copy(),
            "torque_rms": float(np.sqrt(np.mean(self.last_torques ** 2))),
            "terrain_profile": self.last_terrain_profile.copy(),
            "overhead_min": float(self.last_overhead_min),
            "learned_height": float(self.target_height),
            "learned_lift": float(self.step_lift),
            "learned_rear_lift": float(self.rear_step_lift),
            "learned_bound": float(self.gait_bound),
            "emergent_behavior": self.nav_state_label,
            "progress_m": float(self.progress_m),
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32).ravel()
        if act_arr.size < self.action_dim:
            pad = np.zeros(self.action_dim - act_arr.size, dtype=np.float32)
            act = np.clip(np.concatenate([act_arr, pad]).astype(np.float32), -1.0, 1.0)
        else:
            act = np.clip(act_arr[: self.action_dim].reshape(self.action_dim), -1.0, 1.0)

        if not self.manual_override:
            # Learned PMTG posture, front/rear foot clearance, steering, and speed directly from policy [12:17]
            raw_h = float(np.clip(0.288 + 0.108 * float(act[12]), 0.180, 0.318))
            raw_flift = float(np.clip(0.115 + 0.100 * float(act[13]), 0.045, 0.215))
            raw_yaw = float(np.clip(1.60 * float(act[14]), -1.60, 1.60))
            raw_vx = float(np.clip(0.82 + 0.73 * float(act[15]), 0.25, 1.55))
            raw_rlift = float(np.clip(0.135 + 0.105 * float(act[16]), 0.055, 0.240))
            alpha = 0.38
            self.target_height = (1.0 - alpha) * self.target_height + alpha * raw_h
            self.step_lift = (1.0 - alpha) * self.step_lift + alpha * raw_flift
            self.rear_step_lift = (1.0 - alpha) * self.rear_step_lift + alpha * raw_rlift
            self.command = np.array(
                [
                    (1.0 - alpha) * float(self.command[0]) + alpha * raw_vx,
                    0.0,
                    (1.0 - alpha) * float(self.command[2]) + alpha * raw_yaw,
                ],
                dtype=np.float32,
            )

        joint_alpha = 0.42
        self.filtered_joint_act = (1.0 - joint_alpha) * self.filtered_joint_act + joint_alpha * act[:12]
        q_target = self._cpg_reference() + self.action_scale * self.filtered_joint_act

        # Scheduled domain-randomized pushes
        if self.random_pushes and self.step_count == self.next_push_step:
            mag = float(self.np_random.uniform(*self.push_force_range))
            ang = float(self.np_random.uniform(0.0, 2.0 * np.pi))
            self.apply_external_kick((mag * np.cos(ang), mag * np.sin(ang)), duration_steps=8)
            self._schedule_next_push()

        if self.kick_steps_remaining > 0:
            self.data.xfrc_applied[self.trunk_body_id, :3] = self.active_kick_force
            self.kick_steps_remaining -= 1
        else:
            self.data.xfrc_applied[self.trunk_body_id, :3] = 0.0

        kp = self.base_kp * self.kp_scale
        kd = self.base_kd * self.kd_scale

        torques = np.zeros(12, dtype=np.float32)
        for _ in range(self.n_substeps):
            q = self.data.qpos[7:19]
            qd = self.data.qvel[6:18]
            tau = np.clip(kp * (q_target - q) - kd * qd, -65.0, 65.0)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)
            torques = tau.astype(np.float32)

        self.last_torques = torques
        self.step_count += 1
        speed_mag = abs(float(self.command[0])) + 0.35 * abs(float(self.command[2]))
        eff_freq = float(np.clip(2.25 + 0.95 * max(0.0, speed_mag - 0.45), 2.25, 3.35))
        self.gait_phase = (self.gait_phase + eff_freq * self.dt) % 1.0

        grav_body, linvel_body, angvel_body = self._body_velocities()
        trunk_z = float(self.data.qpos[2])
        foot_z_min = min(float(self.data.geom_xpos[fid, 2]) - 0.022 for fid in self.foot_geom_ids)
        true_ground = self._ground_z_at(float(self.data.qpos[0]), float(self.data.qpos[1]))
        contacts = self._foot_contacts()
        if true_ground > -0.5:
            ground_z = min(max(0.0, foot_z_min), true_ground)
            if float(np.sum(contacts)) >= 1.0:
                self._last_valid_ground_z = true_ground
        else:
            ground_z = self._last_valid_ground_z
        rel_height = float(trunk_z - ground_z)

        # Check physical obstacle collisions (trunk vs walls/roofs, roof vs body, belly & limb snag vs steps)
        body_obs_hit = False
        roof_hit = False
        wall_hit = False
        belly_hit = False
        limb_snag = False
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self._trunk_core_id and g2 in self._group0_geom_ids) or (
                g2 == self._trunk_core_id and g1 in self._group0_geom_ids
            ):
                belly_hit = True
            if (g1 in self._leg_nonfoot_ids and g2 in self._group0_geom_ids) or (
                g2 in self._leg_nonfoot_ids and g1 in self._group0_geom_ids
            ):
                limb_snag = True
            if (g1 in self._trunk_geom_ids and g2 in self._group2_geom_ids) or (
                g2 in self._trunk_geom_ids and g1 in self._group2_geom_ids
            ):
                body_obs_hit = True
                if g1 in self._roof_geom_ids or g2 in self._roof_geom_ids:
                    roof_hit = True
                else:
                    wall_hit = True
            elif g1 in self._roof_geom_ids or g2 in self._roof_geom_ids:
                limb_snag = True

        # Refresh exteroceptive elevation & overhead buffers on current post-step state before reward shaping
        self.scan_perception()

        # Pure physics parkour reward (dense gradient + high-water-mark progress + anti-squat)
        prev_wp = int(self._wp_idx)
        goal_body, e_ct, tangent_w, wp_now = self._track_guidance()
        r_wp = 1.5 if (wp_now != prev_wp) else 0.0
        v_world_xy = self.data.qvel[0:2].astype(np.float32)
        v_prog = float(np.dot(v_world_xy, tangent_w))
        self._signed_progress_m += v_prog * self.dt
        if self._signed_progress_m > self._best_progress_m:
            self._best_progress_m = self._signed_progress_m
        self.progress_m = float(self._best_progress_m)
        v_prog_rew = float(np.clip(v_prog, -0.35, 1.65))

        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw_now = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        yaw_track = float(np.arctan2(float(tangent_w[1]), float(tangent_w[0])))
        yaw_err = float((yaw_track - yaw_now + np.pi) % (2.0 * np.pi) - np.pi)

        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        in_chicane = (self.course == "full_gauntlet") and (px > 8.6 and py > -1.85)
        ct_weight = 0.12 if in_chicane else 1.50

        if float(np.hypot(px - float(self._stall_ref_pos[0]), py - float(self._stall_ref_pos[1]))) >= 0.22:
            self._stall_ref_pos[:] = (px, py)
            self._stall_steps = 0
        else:
            self._stall_steps += 1
        stalled_now = bool(self.terminate_on_stall and (self._stall_steps >= 85))
        self.stalled = stalled_now

        airborne = float(np.sum(contacts)) < 0.5
        r_climb = 0.0
        if true_ground > -0.5 and float(np.sum(contacts)) >= 1.0:
            dz_gain = true_ground - self._prev_valid_ground
            if dz_gain > 0.08 and v_prog > 0.05 and not roof_hit:
                r_climb = 2.5
            self._prev_valid_ground = true_ground

        # Sheer cliff drop survival & clean touchdown absorption shaping
        if airborne and true_ground > -0.5:
            air_h = trunk_z - true_ground
            if air_h > 0.45:
                self._air_drop_peak_dz = max(self._air_drop_peak_dz, float(air_h - 0.32))
        r_air_level = (
            (2.5 * max(0.0, -float(grav_body[2])) - 1.8 * max(0.0, float(grav_body[0])) - 3.5 * float(grav_body[1] ** 2))
            if (airborne and true_ground > -0.5 and self._air_drop_peak_dz > 0.18)
            else 0.0
        )
        if not airborne and float(np.sum(contacts)) >= 2.0 and self._air_drop_peak_dz >= 0.30:
            self._pending_drop_land = self._air_drop_peak_dz
            self._air_drop_peak_dz = 0.0
            self._post_land_steps = 1
        r_drop_land = 0.0
        if self._pending_drop_land > 0.0:
            self._post_land_steps += 1
            if float(grav_body[2]) < -0.65 and trunk_z >= -0.35 and self._post_land_steps >= 6:
                r_drop_land = 10.0 if self._pending_drop_land >= 0.70 else 5.0
                self._pending_drop_land = 0.0
            elif self._post_land_steps > 12:
                self._pending_drop_land = 0.0

        open_sky = (self.last_overhead_min > 0.82) or (float(np.min(self.last_terrain_grid[:, 0:4])) < -0.25)
        r_prog = 5.2 * v_prog_rew
        r_heading = (0.55 if v_prog >= 0.12 else 0.10) * float(np.cos(yaw_err))
        r_alive = 0.35 if v_prog >= 0.12 else 0.0
        r_crouch = 0.80 if (not open_sky and float(np.max(self.last_terrain_grid[:, 1:4])) <= 0.04 and self.target_height <= 0.235 and not roof_hit) else 0.0
        p_ct = ct_weight * (e_ct ** 2) + (0.0 if in_chicane else 4.0 * (max(0.0, abs(e_ct) - 0.65) ** 2))
        p_stall = 1.20 if (v_prog < 0.05 and self._stall_steps >= 20) else 0.0
        p_body_hit = 6.0 if roof_hit else (3.5 if body_obs_hit else 0.0)
        p_belly = 1.20 if (belly_hit and v_prog < 0.15) else 0.0
        p_limb_snag = 0.60 if (limb_snag and v_prog < 0.15) else 0.0
        p_orient = (
            10.0 * float(grav_body[1] ** 2)
            + 0.35 * float(grav_body[0] ** 2)
            + 0.25 * float(angvel_body[0] ** 2 + angvel_body[1] ** 2)
        )
        on_flat_solid = (
            not airborne
            and float(np.min(self.last_terrain_grid[:, 1:6])) >= -0.15
            and float(np.max(self.last_terrain_grid[:, 2:6])) <= 0.04
        )
        p_lift_effort = (
            0.35 * (
                max(0.0, self.step_lift - 0.115) ** 2
                + max(0.0, self.rear_step_lift - 0.125) ** 2
            )
            if on_flat_solid
            else 0.0
        )
        feet_in_void = 0
        for fid in self.foot_geom_ids:
            fx, fy, fz = float(self.data.geom_xpos[fid, 0]), float(self.data.geom_xpos[fid, 1]), float(self.data.geom_xpos[fid, 2])
            if fz < -0.04 or (fz < self._last_valid_ground_z - 0.14 and self._ground_z_at(fx, fy) < -0.5):
                feet_in_void += 1
        p_foot_void = 1.2 * float(feet_in_void)
        p_posture_effort = (
            3.2 * max(0.0, 0.285 - self.target_height) / 0.095
        ) if open_sky else 0.0
        da12 = act[:12] - self.prev_action[:12]
        da5 = act[12:17] - self.prev_action[12:17]
        dda12 = act[:12] - 2.0 * self.prev_action[:12] + self.prev_prev_action[:12]
        qd_now = self.data.qvel[6:18].astype(np.float32)
        qdd = (qd_now - self.prev_qd) / self.dt
        p_action_rate = 0.32 * float(np.sum(da12 ** 2)) + 0.25 * float(np.sum(da5 ** 2))
        p_action_jerk = 0.22 * float(np.sum(dda12 ** 2))
        p_qdd = 1.5e-7 * float(np.sum(qdd ** 2))
        p_power = 0.0003 * float(np.sum(np.abs(torques * qd_now)))
        p_resid_mag = (
            0.015 * float(np.sum(act[:12] ** 2)) + 0.20 * ((v_prog - float(self.command[0])) ** 2)
        ) if on_flat_solid else 0.0
        p_torque = 0.00025 * float(np.sum(torques ** 2))

        reward = (r_prog + r_heading + r_alive + r_crouch + r_air_level) - (
            p_ct + p_stall + p_body_hit + p_belly + p_limb_snag + p_orient + p_lift_effort
            + p_foot_void + p_posture_effort + p_action_rate + p_action_jerk + p_qdd + p_power + p_resid_mag + p_torque
        )
        reward = float(reward * self.dt * 10.0) + 6.5 * max(0.0, min(v_prog, 1.65)) * self.dt + r_climb + r_drop_land + r_wp

        died_in_void = bool(trunk_z < -0.35)
        self.died_in_void = died_in_void
        off_track = bool(self.terminate_off_track and (not in_chicane) and abs(e_ct) > 1.45)
        pancake_raw = bool(
            rel_height < 0.065
            and trunk_z < 0.085
            and grav_body[2] < -0.82
            and abs(grav_body[0]) < 0.25
            and v_prog < 0.08
            and -0.05 < true_ground < 0.05
        )
        self._pancake_steps = (self._pancake_steps + 1) if pancake_raw else 0
        pancake = bool(self._pancake_steps >= 6)
        fell = bool(
            died_in_void
            or grav_body[2] > 0.15
            or abs(grav_body[1]) > 0.90
            or pancake
            or off_track
            or not np.all(np.isfinite(self.data.qpos))
        )
        if died_in_void:
            reward -= 35.0
        elif fell or stalled_now:
            reward -= 25.0
        terminated = bool(fell or stalled_now)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        # Emergent behavior readout purely from policy's learned outputs + physical state
        vz = float(self.data.qvel[2])
        if self.died_in_void:
            self.nav_state_label = "VOID DEATH - RESETTING"
        elif self.stalled:
            self.nav_state_label = "STALLED - RESETTING"
        elif (airborne and true_ground < -0.5) or (np.min(self.last_terrain_profile[:3]) < -0.50 and self.step_lift >= 0.13):
            self.nav_state_label = "RL: VOID LEAP"
        elif grav_body[0] < -0.45:
            self.nav_state_label = "RL: VERTICAL CLIMB"
        elif (airborne and vz < -0.35) or (ground_z > 0.14 and np.min(self.last_terrain_profile[:2]) < -0.14):
            self.nav_state_label = "RL: CLIFF DROP"
        elif self.target_height <= 0.235:
            self.nav_state_label = "RL: CROUCHING"
        elif self.step_lift >= 0.150 or ground_z > 0.12:
            self.nav_state_label = "RL: VAULTING"
        elif abs(float(self.command[2])) >= 0.42:
            self.nav_state_label = "RL: STEERING"
        else:
            self.nav_state_label = "RL: TROTTING"

        self.prev_prev_action = self.prev_action.copy()
        self.prev_action = act.copy()
        self.prev_qd = qd_now.copy()
        obs = self._get_obs()
        info = self._get_info(obs)
        info["fallen"] = fell
        info["died_in_void"] = died_in_void
        info["stalled"] = stalled_now
        info["belly_hit"] = belly_hit
        info["body_obs_hit"] = body_obs_hit
        info["roof_hit"] = roof_hit
        info["wall_hit"] = wall_hit
        info["action_rate"] = float(np.linalg.norm(da12))
        info["action_jerk"] = float(np.linalg.norm(dda12))
        info["vel_error"] = float(abs(float(self.command[0]) - float(linvel_body[0])))
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, cam)
        trunk_pos = self.data.qpos[0:3]
        quat = self.data.qpos[3:7]
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw_rad = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        yaw_deg = float(np.degrees(yaw_rad))
        cam.lookat[:] = [
            float(trunk_pos[0]) + 0.22 * np.cos(yaw_rad),
            float(trunk_pos[1]) + 0.22 * np.sin(yaw_rad),
            max(0.25, float(trunk_pos[2]) - 0.05),
        ]
        if self.camera_mode == "side":
            cam.azimuth = yaw_deg - 90.0
            cam.elevation = -14.0
            cam.distance = 1.88
        elif self.camera_mode == "overhead":
            cam.azimuth = yaw_deg
            cam.elevation = -48.0
            cam.distance = 2.45
        else:
            cam.azimuth = yaw_deg
            cam.elevation = -17.0
            cam.distance = 1.68
        self._renderer.update_scene(self.data, camera=cam, scene_option=self._vopt)
        rgb = self._renderer.render()
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        _, linvel_body, _ = self._body_velocities()
        contacts = self._foot_contacts()
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (10, 10), (358, 168), (14, 18, 26), -1)
        cv2.rectangle(frame, (10, 10), (358, 168), (64, 80, 105), 1)
        cv2.putText(frame, f"POLICY: {self.active_policy_label}", (18, 28), 0, 0.37, (56, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"COURSE: {COURSE_LABELS.get(self.course, self.course)} | ({trunk_pos[0]:+.1f},{trunk_pos[1]:+.1f})", (18, 47), 0, 0.35, (195, 210, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"RL OUT: h={self.target_height:.2f} fl={self.step_lift:.2f} rl={self.rear_step_lift:.2f} vx={self.command[0]:+.2f}", (18, 66), 0, 0.34, (140, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"ACT: vx={linvel_body[0]:+.2f}m/s vy={linvel_body[1]:+.2f} z={self.data.qpos[2]:.2f}m", (18, 85), 0, 0.36, (120, 240, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, f"PHYS: mu={self.current_friction:.2f} load={self.current_payload:+.1f}kg", (18, 104), 0, 0.36, (230, 215, 150), 1, cv2.LINE_AA)
        kick_mag = float(np.linalg.norm(self.active_kick_force[:2])) if self.kick_steps_remaining > 0 else 0.0
        kick_col = (70, 105, 255) if kick_mag > 0 else (150, 165, 185)
        cv2.putText(frame, f"KICK: {kick_mag:.0f} N | PROG: {self.progress_m:.1f}m", (18, 123), 0, 0.36, kick_col, 2 if kick_mag > 0 else 1, cv2.LINE_AA)
        if "CROUCH" in self.nav_state_label:
            st_col = (250, 195, 50)
        elif "VAULT" in self.nav_state_label or "VERTICAL" in self.nav_state_label or "SCALING" in self.nav_state_label:
            st_col = (80, 165, 255)
        elif "VOID LEAP" in self.nav_state_label:
            st_col = (80, 225, 255)
        elif "VOID DEATH" in self.nav_state_label:
            st_col = (60, 60, 255)
        elif "STALLED" in self.nav_state_label:
            st_col = (70, 105, 255)
        elif "CLIFF" in self.nav_state_label:
            st_col = (180, 120, 255)
        elif "STEER" in self.nav_state_label:
            st_col = (90, 225, 245)
        else:
            st_col = (120, 235, 180)
        cv2.putText(frame, f"STATE: [{self.nav_state_label}]", (18, 142), 0, 0.36, st_col, 1, cv2.LINE_AA)
        ov_col = (250, 195, 50) if self.last_overhead_min < 0.70 else (175, 195, 215)
        cv2.putText(frame, f"OVERHEAD CLEAR: {self.last_overhead_min:.2f}m", (18, 160), 0, 0.36, ov_col, 1, cv2.LINE_AA)

        # Foot contact LEDs (top-right)
        cv2.rectangle(frame, (w - 196, 10), (w - 10, 62), (14, 18, 26), -1)
        cv2.rectangle(frame, (w - 196, 10), (w - 10, 62), (64, 80, 105), 1)
        cv2.putText(frame, "FOOT CONTACTS", (w - 186, 27), 0, 0.38, (180, 195, 215), 1, cv2.LINE_AA)
        for idx, (label, active) in enumerate(zip(("FL", "FR", "RL", "RR"), contacts)):
            bx = w - 186 + idx * 44
            fill = (65, 200, 110) if active > 0.5 else (48, 56, 70)
            cv2.rectangle(frame, (bx, 34), (bx + 36, 54), fill, -1)
            cv2.putText(frame, label, (bx + 8, 48), 0, 0.36, (255, 255, 255) if active > 0.5 else (150, 160, 175), 1, cv2.LINE_AA)

        # Terrain Elevation Scan Mini-Profile (bottom-left)
        tx0, ty0, tx1, ty1 = 10, h - 108, 198, h - 10
        cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), (14, 18, 26), -1)
        cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), (64, 80, 105), 1)
        cv2.putText(frame, "TERRAIN RAY SCAN (m)", (tx0 + 8, ty0 + 16), 0, 0.35, (185, 205, 225), 1, cv2.LINE_AA)
        base_y = ty1 - 44
        cv2.line(frame, (tx0 + 10, base_y), (tx1 - 10, base_y), (55, 70, 92), 1)
        pts = []
        for idx, dz in enumerate(self.last_terrain_profile):
            px_t = tx0 + 16 + int(idx * (tx1 - tx0 - 32) / max(1, len(self.last_terrain_profile) - 1))
            py_t = int(np.clip(base_y - float(dz) * 55.0, ty0 + 22, ty1 - 22))
            pts.append((px_t, py_t))
            dot_c = (80, 175, 255) if dz > 0.025 else ((195, 110, 255) if dz < -0.06 else (90, 220, 140))
            cv2.circle(frame, (px_t, py_t), 3, dot_c, -1)
        if len(pts) >= 2:
            cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (120, 210, 255), 1, cv2.LINE_AA)
        if self.last_overhead_min < 0.70:
            cv2.line(frame, (tx0 + 12, ty0 + 26), (tx1 - 12, ty0 + 26), (50, 195, 250), 2)
        cv2.putText(frame, "BLIND ZEROED" if self.blind_mode else "ACTIVE PERCEPTION", (tx0 + 8, ty1 - 7), 0, 0.34, (110, 120, 255) if self.blind_mode else (110, 230, 160), 1, cv2.LINE_AA)

        # LiDAR Mini-Radar (bottom-right)
        rx0, ry0, rx1, ry1 = w - 146, h - 114, w - 10, h - 10
        cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (14, 18, 26), -1)
        cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (64, 80, 105), 1)
        cx_r, cy_r = (rx0 + rx1) // 2, ry1 - 24
        max_r_m = 3.5
        px_per_m = 56.0 / max_r_m
        cv2.ellipse(frame, (cx_r, cy_r), (int(1.5 * px_per_m), int(1.5 * px_per_m)), 0, 180, 360, (44, 58, 78), 1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx_r, cy_r), (int(3.0 * px_per_m), int(3.0 * px_per_m)), 0, 180, 360, (44, 58, 78), 1, cv2.LINE_AA)
        cv2.circle(frame, (cx_r, cy_r), 3, (56, 210, 255), -1)
        lidar_min = float(np.min(self.last_lidar_ranges)) if len(self.last_lidar_ranges) else max_r_m
        for ang, dist in zip(self.last_lidar_angles, self.last_lidar_ranges):
            px = int(round(cx_r - float(dist) * np.sin(float(ang)) * px_per_m))
            py = int(round(cy_r - float(dist) * np.cos(float(ang)) * px_per_m))
            px = int(np.clip(px, rx0 + 4, rx1 - 4))
            py = int(np.clip(py, ry0 + 4, ry1 - 18))
            col = (70, 90, 255) if dist < 0.6 else ((40, 195, 250) if dist < 1.2 else (90, 220, 130))
            cv2.line(frame, (cx_r, cy_r), (px, py), (36, 48, 66), 1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 2, col, -1)
        min_col = (70, 90, 255) if lidar_min < 0.6 else ((40, 195, 250) if lidar_min < 1.2 else (190, 210, 225))
        cv2.putText(frame, f"LIDAR MIN: {lidar_min:.2f}m", (rx0 + 8, ry1 - 6), 0, 0.36, min_col, 1, cv2.LINE_AA)

        if kick_mag > 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (60, 80, 255), 4)
            fx, fy = float(self.active_kick_force[0]), float(self.active_kick_force[1])
            f_body = _quat_rotate_inverse(quat, np.array([fx, fy, 0.0], dtype=np.float32))
            dx_px = int(np.clip(-f_body[1] / max(1.0, kick_mag) * 75.0, -75, 75))
            dy_px = int(np.clip(-f_body[0] / max(1.0, kick_mag) * 55.0, -55, 55))
            tip = (w // 2, h // 2 + 20)
            tail = (tip[0] - dx_px, tip[1] - dy_px)
            if tail == tip:
                tail = (tip[0] - 50, tip[1])
            cv2.arrowedLine(frame, tail, tip, (60, 95, 255), 4, tipLength=0.32)
            cv2.putText(frame, f"PUSH [{fx:+.0f}, {fy:+.0f}] N", (min(tail[0], tip[0]) - 30, min(tail[1], tip[1]) - 10), 0, 0.52, (80, 130, 255), 2, cv2.LINE_AA)

        if self.died_in_void:
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (20, 15, 190), -1)
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (95, 120, 255), 2)
            cv2.putText(frame, "FELL INTO VOID - ROBOT DESTROYED", (88, h // 2 + 4), 0, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
        elif self.wiped_out:
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (24, 24, 175), -1)
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (110, 130, 255), 2)
            cv2.putText(frame, "WIPEOUT / STABILITY LOST - RESETTING ROBOT...", (56, h // 2 + 4), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        elif self.stalled:
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (24, 90, 185), -1)
            cv2.rectangle(frame, (36, h // 2 - 34), (w - 36, h // 2 + 24), (80, 195, 255), 2)
            cv2.putText(frame, "STALLED / BLOCKED - RESETTING ROBOT...", (68, h // 2 + 4), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

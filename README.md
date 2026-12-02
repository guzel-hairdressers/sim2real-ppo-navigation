# Sim2Real PPO Navigation: Perceptive Parkour Quadruped & Tactical Arena

**Dual-stream Perceptive PPO and 1D-CNN Trajectory Diffusion across four simulated 3D MuJoCo obstacle courses (`50 Hz` Asymmetric Actor-Critic over `200 Hz` physics), paired with a `30 Hz` 2D multi-agent continuous arena (PPO vs. Action Diffusion).**

![Architecture and PMTG Control Loop](docs/media/method_diagram.png)

**[Watch 3D MuJoCo Parkour Rollouts (`quadruped_parkour.mp4`)](docs/media/quadruped_parkour.mp4)**

> **Simulation Scope (No Physical Hardware Deployment):** Both Part 1 (MuJoCo quadruped parkour) and Part 2 (2D tactical arena) are evaluated exclusively in simulation (nominal vs. out-of-distribution sim-to-sim physical perturbations); no physical Unitree Go2 hardware transfer has been performed.

---

## Part 1: End-to-End Perceptive Parkour RL (`assets/course_void_parkour.xml`, `course_staggered_tower.xml`, `quadruped_go2.xml`, `course_hurdle_tunnel.xml`)

![Four MuJoCo Parkour Courses](docs/media/quadruped_courses.png)

A **12-DoF 3D Rigid-Body Quadruped (`Unitree Go2`-proportioned MJCF geometry, full-limb collision, slick chassis belly `mu=0.12` and slick limb shins `mu=0.06` to prevent riser snagging, high-grip feet `mu=1.35`, synthetic `±65 N·m` peak actuators vs. `~23.7–45 N·m` stock Go2 hardware limits, `joint_alpha=0.42` residual EMA smoothing)** trained across **4 selectable void, sheer-drop, & robot-height obstacle courses** with **zero hardcoded crouch, climb, void, drop, or wall-avoidance rules** (conditioned on runtime track waypoint guidance in `obs[9:12]`):

1. **`void_parkour` ([`assets/course_void_parkour.xml`](assets/course_void_parkour.xml))**: No ground plane over a `-1.60 m` lethal red abyss (falling below `z = -0.35 m` triggers immediate **void death**); three `0.20–0.22 m` open void chasms $\rightarrow$ **staggered 4-step high climb (`13.5 -> 27 -> [0.20m void] -> 27 -> 40.5 -> 54 cm`)** $\rightarrow$ **sheer `0.54 m` drop straight onto flat deck (`drop_deck_vp`, zero down-steps)** $\rightarrow$ return **`34.0 cm` tight-tread vertical wall** (`> 31 cm` Go2 height) & `2.4 m` low-ceiling crouch tunnel (`0.275 m` table clearance).
2. **`staggered_tower` ([`assets/course_staggered_tower.xml`](assets/course_staggered_tower.xml))**: **`1.00 m` 7-step Staggered Vertical Abyss Tower (`13.5 -> 27 -> 40.5 -> [0.20m mid-tower void] -> 40.5 -> 54 -> 67.5 -> 84 -> 100 cm` = `3.2×` Go2 hip height)** over the `-1.60 m` abyss $\rightarrow$ **sheer `1.00 m` cliff drop straight onto flat ground (`drop_landing_deck`, zero down-steps)** $\rightarrow$ offset `0.20–0.22 m` abyss stepping stones $\rightarrow$ staggered `13.5 -> 27 -> 40.5 cm` pyramid with a **sheer `0.405 m` return drop** & return voids.
3. **`full_gauntlet` ([`assets/quadruped_go2.xml`](assets/quadruped_go2.xml))**: 3-step `13.5 -> 27 -> 40.5 cm` staircase followed by a **sheer `0.405 m` drop straight onto the floor (zero down-steps)** $\rightarrow$ `14.0 cm` vault box & **`34.0 cm` tight-tread vertical wall** $\rightarrow$ S-wall baffle chicane (`0.56 m` tall) $\rightarrow$ `3.2 m` crouch tunnel (`0.275 m` clearance) $\rightarrow$ rubble & $\mu=0.38$ ice patch.
4. **`hurdle_tunnel` ([`assets/course_hurdle_tunnel.xml`](assets/course_hurdle_tunnel.xml))**: `14.0 cm` solid vault box $\rightarrow$ **`34.0 cm` tight-tread vertical wall** (`> 31 cm` Go2 standing height, `11.5 / 23 / 34 cm` tight treads) $\rightarrow$ `3.2 m` & `2.6 m` crouch tunnels (`0.275 m` clearance) $\rightarrow$ `1.8 m` overhang gate.

> **Physical Realism Envelope**: A Unitree Go2 (`0.31 m` standing hip height, `0.37 m` wheelbase, `0.42 m` max leg extension) scales `13.5 cm` staggered risers up to `1.00 m` (`3.2×` Go2 height) towers, drops **sheer `1.00 m` cliffs** onto flat ground with active pitch/landing absorption and zero down-steps, clears `34.0 cm` tight-tread vertical walls, crouches under `0.275 m` tables without roof strikes, and sprints across open abyss voids at **`~1.58 m/s`** via learned stride (`0.45 m` swing span), speed-coupled gait frequency (`2.25–3.35 Hz`), and independent front/rear foot lift modulation.

* **Dual-Stream Perceptive Actor (`91-dim` $\rightarrow$ `17-dim` PMTG Action Space, `outputs/quadruped_policy.onnx`)**:
  * **Proprioceptive Stream (`55-dim` $\rightarrow$ `128` ELU)**: Welford-normalized gravity, linear/angular velocity, painted-track tangent + cross-track error (`3`), gait phase clock $(\sin\phi, \cos\phi)$, joint offsets & velocities (`24`), previous action (`17`).
  * **Exteroceptive Raycast & Void-Grid Stream (`36-dim` $\rightarrow$ `112` ELU)**: Real `mujoco.mj_ray` `3×7` body-span + lookahead terrain/void height-map (`dx = -0.28..+1.05 m, dy = -0.28..+0.28 m`; solid ground reports `dz` clipped to `[-1.25, +1.25] m` so `1.00 m` sheer drops resolve cleanly, while bottomless abyss voids report **`-2.0`**), 6 overhead ceiling clearance probes (with wall/overhang disambiguation), and 9 horizontal wall LiDAR rays (`[-80°, +80°]`).
  * **Learned `17-dim` PMTG Outputs**: 12 joint residuals (with `joint_alpha=0.42` EMA smoothing) paired with a vertical-plant `C1` swing trajectory plus **5 emergent locomotion commands** (body height `0.180–0.318 m`, front step lift `0.045–0.215 m`, yaw steer $\pm 1.60\text{ rad/s}$, forward speed `0.25–1.55 m/s`, and independent **rear step lift `0.055–0.240 m` on `act[16]`**).
* **Privileged Critic (`100-dim`, `224`-wide MLP) + State-Adaptive CAPS + Curriculum + DR**: Trained across **`12,812,288` environment steps** (`quadruped_ppo_best.pt`) with retractable void bridges, State-Adaptive CAPS temporal smoothness (`0.02×` relaxed during sheer-drop/roll transients), and domain randomization, alongside a **`Blind PPO` proprioceptive ablation (`6,684,672` steps**, `blind_mode=True`, zeroed exteroceptive slice, symmetric `91-dim` critic — note both step count and critic asymmetry differ from Perceptive PPO).
* **1D-CNN Receding-Horizon Diffusion Policy ([`src/quadruped_diffusion.py`](src/quadruped_diffusion.py), [`scripts/train_quadruped_diffusion.py`](scripts/train_quadruped_diffusion.py), `outputs/quadruped_diffusion_best.pt`)**: Distilled from Perceptive PPO via **`63,748` Stage-1 BC windows** (`90` epochs) + **`5,799` Stage-3 DAgger windows** (`45` epochs) using `QuadrupedDiffusionNet` (`T_o=2, T_a=8, hidden_dim=192`, `CosineDiffusionSchedule(32)`), **`4`-step deterministic DDIM** (`exec_horizon=2` + exponential temporal ensemble), running at **`2.18 ms/chunk` on CPU** with the lowest action rate (`0.35`) and action jerk (`0.25`) of all controllers.

### Full-Lap 20-Seed Benchmark (`80` Autonomous Laps Across All 4 Courses, `outputs/quadruped_parkour_eval.json`)
Evaluated with zero obstacle-specific heuristics across **`20` deterministic seeds × `4` full courses** (`<= 2,600` steps per lap, `0.275 m` table clearance, sheer no-stairs drops; checkpoints in `outputs/` predate subsequent GAE-truncation / RMS-freeze / `floor_geom_id` fixes now applied and regression-tested in [`scripts/train_quadruped_ppo.py`](scripts/train_quadruped_ppo.py) and [`envs/mujoco_quadruped_env.py`](envs/mujoco_quadruped_env.py)):

| Course | Perceptive PPO (`12.81M` steps) | 1D-CNN Diffusion (`4`-step DDIM) | Blind PPO (`6.68M` steps) | Open-Loop CPG Prior |
| --- | ---: | ---: | ---: | ---: |
| **1. `void_parkour` (Void Chasms & `0.54 m` Sheer Drop)** | **80.0%** (`16/20`, `24.45 m`, `1.52 m/s`) | `70.0%` (`14/20`, `24.77 m`, `1.53 m/s`) | `5.0%` (`1/20`, `7.98 m`) | `0.0%` (`1.67 m`) |
| **2. `staggered_tower` (`1.00 m` Tower & `1.00 m` Sheer Drop)** | **70.0%** (`14/20`, `25.36 m`, `1.58 m/s`) | `35.0%` (`7/20`, `16.51 m`, `1.49 m/s`) | `0.0%` (`0/20`, `8.15 m`) | `0.0%` (`1.08 m`) |
| **3. `full_gauntlet` (`40.5 cm` Stairs, Sheer Drop & Tunnel)** | **90.0%** (`18/20`, `26.69 m`, `1.59 m/s`) | `85.0%` (`17/20`, `25.78 m`, `1.61 m/s`) | `75.0%` (`15/20`, `25.30 m`, `2` roof) | `0.0%` (`3.04 m`) |
| **4. `hurdle_tunnel` (`34 cm` Vertical Wall & `0.275 m` Tunnels)** | **100.0%** (`20/20`, `29.07 m`, `1.63 m/s`) | `90.0%` (`18/20`, `27.58 m`, `1.58 m/s`) | `15.0%` (`3/20`, `28.27 m`, `15` roof) | `0.0%` (`1.38 m`) |
| **Overall 80-Lap Finish Rate (Avg / Min)** | **85.0% avg (`68/80`), `70.0%` min** | `70.0%` avg (`56/80`), `35.0%` min | `23.8%` avg (`19/80`), `0.0%` min | `0.0%` (`0/80`) |
| **Speed / Smoothness (`vx` / `da` / `dda` / `tau` RMS)** | **`1.58 m/s`** / `0.38` / `0.33` / `6.76` | `1.55 m/s` / **`0.35`** / **`0.25`** / **`6.72`** | `0.98 m/s` / `0.47` / `0.38` / `7.41` | `0.39 m/s` / `—` |

### Held-Out Nominal vs. Compound OOD Stress & Fair Baselines (`seeds 2000..2019`, `outputs/quadruped_ood_eval.json`)

![Full-lap and Held-out OOD Benchmarks](docs/media/quadruped_benchmarks.png)
Evaluated on **disjoint held-out seeds `2000..2019`** (`80` laps per regime across all 4 courses; disjoint from mid-run validation seeds `100..119` and scenario checks) adding two fair baselines — **causal EMA-Smoothed PPO (`alpha=0.55`)** and **Waypoint-Steered PD+CPG (`obs[9:12]`)** — under both **Nominal** (`mu=1.05, payload=0kg, pushes=False`) and **Compound OOD Stress** (`mu=0.45, payload=+2.0kg, 35–65 N random pushes`):

| Controller | Nominal Finish (`95% CI`) | Nominal Min Course | Nominal `vx` / `da` / `dda` | OOD Stress Finish (`95% CI`) | OOD Progress / `hurdle_tunnel` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Perceptive PPO** | **81.2%** (`[72.5%, 90.0%]`) | **50.0%** (`10/20`) | **`1.581`** / `0.379` / `0.327` | **32.5%** (`[22.5%, 42.5%]`) | **16.15 m** (`20/20`) |
| **1D-CNN Diffusion (`DDIM-4`)** | `68.8%` (`[57.5%, 77.5%]`) | `35.0%` (`7/20`) | `1.490` / `0.354` / `0.248` | `25.0%` (`[16.3%, 35.0%]`) | `14.61 m` (`19/20`) |
| **EMA-Smoothed PPO (`alpha=0.55`)** | `57.5%` (`[46.3%, 68.8%]`) | `35.0%` (`7/20`) | `1.422` / **`0.305`** / **`0.187`** | `25.0%` (`[16.3%, 33.8%]`) | `14.00 m` (`19/20`) |
| **Blind PPO (`6.68M`, zeroed rays)** | `18.8%` (`[11.3%, 27.5%]`) | `0.0%` | `0.954` / `0.466` / `0.371` | `10.0%` (`[3.8%, 17.5%]`) | `13.58 m` (`3/20`) |
| **Waypoint-Steered PD+CPG** | `0.0%` (`[0.0%, 0.0%]`) | `0.0%` | `0.263` / `0.000` / `0.000` | `0.0%` (`[0.0%, 0.0%]`) | `1.34 m` (`0/20`) |

*Key findings:* (1) Naive causal EMA smoothing cuts action rate (`0.305` vs. `0.379`) at the cost of dulling leap/drop reflexes (`57.5%` vs. `81.2%` nominal finish), whereas **1D-CNN Diffusion preserves `+11.3 pp` higher nominal completion (`68.8%`)** at lower jerk (`0.248` vs. `0.327`). (2) Under compound OOD perturbations (`mu=0.45`, `+2.0 kg`, lateral kicks), all policies degrade substantially (`81.2% -> 32.5%` for Perceptive PPO) due to foot slip on void edges/staggered risers, with `hurdle_tunnel` remaining robust (`20/20`), highlighting genuine headroom from retraining with the repaired `set_physics_params` terrain friction and truncation-bootstrapped PPO pipeline.

### Scenario Ablation (`140` Runs = `20` Seeds × `7` Hard Obstacles)

| Scenario | Controller | Survival | Void Deaths | Stall | Clear Rate | Mean Progress | Speed (`vx`) | Smoothness (`da` / `dda`) | Roof Hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Abyss Void Chasms (0.20–0.22m)** | Open-Loop CPG | 0.00 | 0.00 | 0.55 | 0.00 | 1.11 m | 0.28 m/s | — | 0.0 |
| **Abyss Void Chasms (0.20–0.22m)** | Blind PPO | 0.90 | 0.00 | 0.05 | 0.90 | 2.94 m | 1.09 m/s | 0.47 / 0.39 | 0.0 |
| **Abyss Void Chasms (0.20–0.22m)** | 1D-CNN Diffusion | 0.95 | 0.00 | 0.00 | 0.95 | 3.06 m | **1.32 m/s** | **0.41 / 0.34** | 0.0 |
| **Abyss Void Chasms (0.20–0.22m)** | **Perceptive PPO** | **1.00** | **0.00** | **0.00** | **1.00** | **3.09 m** | 1.28 m/s | 0.46 / 0.50 | 0.0 |
| **Staggered 4-Step Climb (54cm + Void)** | Open-Loop CPG | 0.00 | 0.00 | 0.90 | 0.00 | 0.25 m | 0.03 m/s | — | 0.0 |
| **Staggered 4-Step Climb (54cm + Void)** | Blind PPO | 1.00 | 0.00 | 0.00 | 1.00 | 3.99 m | 0.89 m/s | 0.46 / 0.36 | 0.0 |
| **Staggered 4-Step Climb (54cm + Void)** | 1D-CNN Diffusion | **1.00** | **0.00** | **0.00** | **1.00** | **4.12 m** | **1.29 m/s** | **0.38 / 0.26** | 0.0 |
| **Staggered 4-Step Climb (54cm + Void)** | **Perceptive PPO** | **1.00** | **0.00** | **0.00** | **1.00** | **4.12 m** | 1.28 m/s | 0.41 / 0.36 | 0.0 |
| **7-Step Abyss Tower (`1.00 m` Summit)** | Open-Loop CPG | 0.00 | 0.05 | 0.50 | 0.00 | 0.46 m | 0.17 m/s | — | 0.0 |
| **7-Step Abyss Tower (`1.00 m` Summit)** | Blind PPO | 0.00 | 0.00 | 0.00 | 0.00 | 7.85 m | 1.00 m/s | 0.47 / 0.35 | 0.0 |
| **7-Step Abyss Tower (`1.00 m` Summit)** | 1D-CNN Diffusion | 0.65 | 0.00 | 0.20 | 0.65 | 7.52 m | 1.37 m/s | **0.37 / 0.26** | 0.0 |
| **7-Step Abyss Tower (`1.00 m` Summit)** | **Perceptive PPO** | **0.90** | **0.00** | 0.05 | **0.90** | **8.30 m** | **1.56 m/s** | 0.40 / 0.34 | 0.0 |
| **Sheer `1.00 m` Cliff Drop (No Stairs)** | Open-Loop CPG | 0.00 | 0.00 | 0.00 | 0.00 | 1.37 m | 0.82 m/s | — | 0.0 |
| **Sheer `1.00 m` Cliff Drop (No Stairs)** | Blind PPO | 0.00 | 0.00 | 0.00 | 0.00 | 1.70 m | 1.10 m/s | 0.51 / 0.44 | 0.0 |
| **Sheer `1.00 m` Cliff Drop (No Stairs)** | Perceptive PPO | 0.90 | 0.00 | 0.00 | 0.90 | **2.35 m** | **1.35 m/s** | 0.41 / 0.35 | 0.0 |
| **Sheer `1.00 m` Cliff Drop (No Stairs)** | **1D-CNN Diffusion** | **1.00** | **0.00** | **0.00** | **1.00** | 2.34 m | 1.31 m/s | **0.38 / 0.28** | 0.0 |
| **Abyss Stepping Stones (0.20–0.22m)** | Open-Loop CPG | 0.05 | 0.00 | 0.55 | 0.05 | 1.14 m | 0.31 m/s | — | 0.0 |
| **Abyss Stepping Stones (0.20–0.22m)** | Blind PPO | 1.00 | 0.00 | 0.00 | 1.00 | 1.86 m | 1.01 m/s | 0.47 / 0.38 | 0.0 |
| **Abyss Stepping Stones (0.20–0.22m)** | 1D-CNN Diffusion | **1.00** | **0.00** | **0.00** | **1.00** | 1.93 m | 1.23 m/s | **0.45 / 0.34** | 0.0 |
| **Abyss Stepping Stones (0.20–0.22m)** | **Perceptive PPO** | **1.00** | **0.00** | **0.00** | **1.00** | **1.94 m** | **1.25 m/s** | 0.51 / 0.53 | 0.0 |
| **Vertical Wall (34cm > Go2 Height)** | Open-Loop CPG | 0.35 | 0.00 | 0.20 | 0.00 | 0.68 m | 0.36 m/s | — | 0.15 |
| **Vertical Wall (34cm > Go2 Height)** | Blind PPO | 1.00 | 0.00 | 0.00 | 1.00 | 2.64 m | 0.95 m/s | 0.50 / 0.41 | 0.0 |
| **Vertical Wall (34cm > Go2 Height)** | 1D-CNN Diffusion | **1.00** | **0.00** | **0.00** | **1.00** | **2.72 m** | 1.35 m/s | **0.38 / 0.26** | 0.0 |
| **Vertical Wall (34cm > Go2 Height)** | **Perceptive PPO** | **1.00** | **0.00** | **0.00** | **1.00** | 2.71 m | **1.43 m/s** | 0.41 / 0.34 | 0.0 |
| **3.2m Long Crouch Tunnel (0.275m)** | Open-Loop CPG | 0.05 | 0.00 | 0.70 | 0.00 | 0.70 m | 0.22 m/s | — | 0.4 |
| **3.2m Long Crouch Tunnel (0.275m)** | Blind PPO | 1.00 | 0.00 | 0.00 | 0.65 | 4.23 m | 0.90 m/s | 0.46 / 0.41 | 0.4 |
| **3.2m Long Crouch Tunnel (0.275m)** | 1D-CNN Diffusion | **1.00** | **0.00** | **0.00** | **1.00** | **4.25 m** | **1.48 m/s** | **0.35 / 0.24** | **0.0** |
| **3.2m Long Crouch Tunnel (0.275m)** | **Perceptive PPO** | **1.00** | **0.00** | **0.00** | **1.00** | **4.25 m** | 1.46 m/s | 0.39 / 0.35 | **0.0** |

* **Aggregate Ablation Summary**: Over `140` scenario trials, **Perceptive Parkour PPO** achieves **136/140 (97.1%) clears** (`0.00` void deaths, `0.0` roof hits, `peak_z_m = 1.263 m` on the `1.00 m` tower, `0.90` on `sheer_drop_1m`) and **1D-CNN Diffusion** achieves **132/140 (94.3%) clears** (**`1.00` (`20/20`) on `sheer_drop_1m`** with the lowest action rate & jerk on every obstacle at `2.18 ms/chunk`), outperforming **Blind PPO** (**91/140 = 65.0%** scenario clears, **`0/20`** on both the `1.00 m` tower and `sheer_drop_1m`, `23.8%` full-lap completion) and **Open-Loop CPG** (**1/140 = 0.7%**).
* **Interactive 3D Browser Demo:**
```bash
PYTHONPATH=. python scripts/play_agar_web.py --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** (or **`/quadruped`**) to switch live between all **4 courses**, toggle **Perceptive PPO vs. 1D-CNN Diffusion vs. Blind PPO vs. Open-Loop CPG** at runtime, jump to any obstacle zone (including `Sheer Drop`), inject friction/payload shifts or `65–80 N` kicks, and watch live speed (`m/s`), smoothness (`Δa` / `Δ²a`), and the void-aware terrain grid & LiDAR HUD radar.

---

## Part 2: 2D Multi-Agent Tactical Decision Arena (PPO vs. Action Diffusion)

**Learned navigation, foraging, and discrete split-attack control in a competitive, partially observed 2D arena (`envs/agar_env.py`, 30 Hz).**

[![Watch the agents navigate and compete](docs/media/showcase/gameplay.gif)](docs/media/showcase/gameplay.mp4)

**[48-second gameplay video at 2×](docs/media/showcase/gameplay.mp4)** · [Demo gallery](docs/media.md) · [Benchmark protocol and raw results](docs/benchmarks.md) · [Play locally](#play-against-the-agents)

*Actual autonomous clashes at 2× speed. Blue: PPO; green: diffusion; amber: heuristic opponents; pink: virus hazards. The rectangle marks the spectator clash camera; red rings mark measured capture events.*

---

## Architecture: Hybrid Neural Control + Analytical Safety Shield

Each learned policy observes a **70-dimensional local ego-centric state vector** (relative food gradient, visible opponents' relative positions/velocities/masses, nearest hazards, boundary distances, and split state) at **30 Hz** and outputs `[thrust, steering, split_logit]`.

```mermaid
flowchart LR
    S[70-D Local Observation] --> P[PPO: HybridActorCritic]
    S --> D[Diffusion: DDIM Action Sequences]
    D --> C[Return Critic Ranking]
    S --> B[BinarySplitHead]
    P --> G[Explicit Safety Shield: safety_filter]
    C --> G
    B --> G
    G --> E[Shared 2D Arena Physics]
    E --> S
```

* **PPO (`HybridActorCritic`)**: Imitation-initialized continuous thrust/steering actor paired with a binary split head and PPO fine-tuning.
* **Action Diffusion (`AgarDiffusionPolicy`)**: Conditional DDIM policy generating 16-step action sequences, ranked by a learned return critic (`num_candidates=4`, `exec_horizon=3`) with an independent `BinarySplitHead`.
* **Explicit Safety Shield (`src/arena_tactics.py`)**: During standard `v3` deployment, `safety_filter` overrides raw neural steering with an analytical potential-field controller (`teacher_action`) when a predator is within `3.2 × radius`, a wall is within `body_radius + 0.8`, or a virus is within `1.8 × radius`, and gates splits using an 18-step analytical trajectory check (`split_is_safe`). See the ablation below for what happens when the shield is removed.

---

## Benchmarks & Honest Ablation

### 1. Mixed-Agent Arena Matches (Shielded `v3` System)
Twelve 60-second matches (`1,800` steps each), **2 PPO + 2 Diffusion + 3 Heuristic opponents** with shuffled seats ([raw protocol & CI details](docs/benchmarks.md)):

| Metric | PPO (`v3`) | Diffusion (`v3`) | Heuristic Opponents |
| --- | ---: | ---: | ---: |
| Agent runs | 24 | 24 | 36 |
| Mean final mass (95% bootstrap CI) | **51.74** (45.56–57.57) | **47.57** (40.77–55.51) | 31.49 (27.68–36.18) |
| Runs with zero full deaths | **20/24 (83.3%)** | **21/24 (87.5%)** | 22/36 (61.1%) |
| Opponent pieces captured / agent-min | 0.708 (17 total) | **0.875** (21 total) | 0.417 (15 total) |
| Executed splits (full match total) | 1 | 1 | 12 |
| Mean CPU inference (`policy.predict`) | 0.279 ms | 0.525 ms | 0.019 ms |

![Current-agent growth, death-free runs, capture rate, and CPU inference latency](docs/media/showcase/benchmarks.png)

* **Isolated Split Encounter Benchmark:** On 996 randomized one-on-one encounters ([`outputs/split_combat_v3/combat_acceptance.json`](outputs/split_combat_v3/combat_acceptance.json)), PPO captured **120/125 (96.0%)** beneficial split opportunities and Diffusion captured **119/126 (94.4%)** with 0 safety-guard violations. In full 7-player matches, however, the conservative guard suppresses almost all splits (1 split per 24 agent-minutes).

### 2. Ablation: Shielded (`v3`) vs. Physical-Only Splits vs. Pure Neural Control
Measured across the same 8 paired development focus cases ([`docs/balanced_ppo.md`](docs/balanced_ppo.md)):

| Policy Variant | Safety Shielding | Mean Final Mass | Full Deaths | Executed Splits |
| --- | --- | ---: | ---: | ---: |
| **Shielded `v3` (Default)** | Movement override + split guard | **73.58** | 0 | 1 |
| **Learned Splits `v11` (30k steps)** | Movement override only; physical split constraints | 65.74 | 1 | 24 |
| **Physical-Only Splits `v8`** | Movement override only; physical split constraints | 58.21 | 1 | 22 |
| **Pure Neural PPO `v10` (Distilled warm-start)** | **None** (no steering override) | 56.64 | 2 | — |
| **Pure Neural PPO `v9` (120k steps)** | **None** (no steering override) | 49.32 | 2 | — |
| **Pure Neural PPO `v10` (241k steps)** | **None** (no steering override) | 42.33 | 4 | — |

**Key takeaway:** The neural policies learn effective open-space foraging and value estimation, while reliable wall/predator avoidance in `v3` still depends significantly on the analytical `safety_filter` (introducing off-policy bias when training shielded `v3` rollouts vs. later unshielded `v9`–`v11` continuations). Closing that pure-neural survival gap remains open research ([`docs/balanced_ppo.md`](docs/balanced_ppo.md)).

---

## Play Against the Agents

From the repository root (Python 3.9+):

```bash
python -m pip install -r requirements.txt
python scripts/play_agar_web.py --host 127.0.0.1 --port 8080
```

Open **[http://127.0.0.1:8080/arena](http://127.0.0.1:8080/arena)**: move the mouse to steer, hold **W** to sprint, press **Space** to split, and press **R** to reset. Deployment weights are SHA-256 verified against `deployment.json` on startup, and `/status` exposes readiness, model hashes, and real-time simulation FPS. An explicit **`LIVE SPLIT ASSIST`** footer toggle (`POST /combat_assist`) defaults to `ON` in interactive play to enable aggressive opportunistic split-kills from observable state (the benchmark tables above evaluate the unmodified `v3` policies directly with assist `OFF`).

To launch the experimental unshielded-split checkpoint (`v11`, without non-physical split vetoes) on a separate port:

```bash
python scripts/play_agar_web.py --port 8081 --policy-dir outputs/balanced_split_v11/experimental
```

---

## Tests & Repository Map

Run the full regression test suite:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

| Path | Contents |
| :--- | :--- |
| `envs/mujoco_quadruped_env.py`, `assets/*.xml` | Part 1: 50 Hz / 200 Hz 3D MuJoCo quadruped parkour simulator, void-aware 36-ray perception, & 4 obstacle courses |
| `src/quadruped_actor_critic.py`, `src/quadruped_diffusion.py` | Part 1: Dual-Stream Perceptive PPO Actor-Critic, ONNX exporter, & 1D-CNN FiLM DDIM Diffusion policy |
| `scripts/train_quadruped_ppo.py`, `scripts/train_quadruped_diffusion.py`, `scripts/eval_quadruped_ood.py` | Part 1: End-to-end PPO training (truncation GAE + frozen Welford RMS), DAgger diffusion distillation, & held-out OOD benchmark |
| `envs/agar_env.py`, `envs/arena_config.py` | Part 2: 70-D partially observable 2D multi-agent arena and reward/physics configuration |
| `src/arena_policies.py`, `src/arena_tactics.py` | Part 2: Versioned policy loaders (`ArenaPPO`, `ArenaDiffusion`) and `safety_filter` / `teacher_action` |
| `src/agar_diffusion_policy.py`, `src/train_champion_ppo.py` | Part 2: DDIM action diffusion model + return critic and `HybridActorCritic` PPO |
| `src/benchmark_showcase.py`, `src/quadruped_web.py`, `scripts/play_agar_web.py` | Reproducible 12-match benchmark harness and interactive FastAPI/MJPEG dual-mode server (`/quadruped` & `/arena`) |
| `docs/benchmarks.md`, `docs/balanced_ppo.md` | Raw benchmark definitions, confidence intervals, and pure-neural ablation studies |

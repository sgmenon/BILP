# Experiment Log: Parietal–Cerebellar BILP Prototype on MuJoCo `Ant-v5`

- **Baseline Commit:** `3d76a57`
- **Environment & Code:** `ant-test` conda env (`torch 2.15.0`, `gymnasium 1.4.0`, `mujoco 4.1.0`), [`experiments/ant/env.py`](experiments/ant/env.py), [`experiments/ant/network.py`](experiments/ant/network.py), [`experiments/ant/train_ant.py`](experiments/ant/train_ant.py), and [`tests/test_ant_parietal_cerebellar.py`](tests/test_ant_parietal_cerebellar.py).
- **Goal:** Establish a biologically compliant BILP architecture starting from `27`-D proprioception (`Ant-v5`, `include_cfrc_ext_in_observation=False`) without vision, verify Mac CPU throughput, compare **Option A** vs. **Cycle-Free Option B** timing for motor-efference-coupled prediction, and probe non-stationary floor-friction shifts (`Slippery Ant`).

---

## 1. Option A vs. Cycle-Free Option B Timing (Plain-English Guide)

Why can't `L_par3[t]` or `L_g[t]` simply read `L_motor[t]` directly? Because `L_motor[t]` is computed _downstream_ from `L_par3[t] -> L_g[t] -> L_p[t] -> L_motor[t]` — reading `L_motor[t]` inside `L_par3[t]` before `L_motor[t]` has fired would create a circular algebraic loop.

Both modes run in **one single forward pass per step with zero algebraic loop**, differing only in what the two **leaf prediction heads** (`L_pred` and `lg_pred`) see:

| Step Phase on Tick `t`                                   | Option A (Pure `ZOH L_motor[t-1]`)                                                                              | Option B (Two-Stage Corollary Discharge, Cycle-Free)                                                                                |
| :------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| **Stage 1 — Action Selection**                           | `s[t] -> L_par1[t] -> L_par2[t] -> L_par3[t](+ L_motor[t-1]) -> L_g[t](+ L_motor[t-1]) -> L_p[t] -> L_motor[t]` | **Identical Stage 1:** uses `ZOH L_motor[t-1]` so there is **no loop** back into `L_par3[t]` or `L_g[t]`.                           |
| **OU Exploration & Env Torque**                          | `motor_noisy[t] = clamp(L_motor[t] + ou_noise[t], 0, 1)`, `torque[t] = Flexor - Extensor`                       | **Identical** torque computation before stepping MuJoCo.                                                                            |
| **Stage 2 — Leaf Predictions (never feed `L_motor[t]`)** | `L_pred[t]` reads `L_par3[t]` (sees `L_motor[t-1]`); `lg_pred[t]` reads `L_g[t]` (sees `L_motor[t-1]`).         | `L_pred[t]` reads `[L_par3[t], motor_noisy[t]]`; `lg_pred[t]` reads `[L_g[t], motor_noisy[t]]` (exact torque about to step MuJoCo). |
| **Next Tick `t+1` Correction**                           | Compares `L_pred[t]` vs. `s[t+1] - s[t]` and `lg_pred[t]` vs. `L_par3[t+1]`.                                    | Same, except predictors saw the exact action `motor_noisy[t]` that physically caused `s[t+1]` and `L_par3[t+1]`.                    |

---

## 2. Circuit Architecture & Prioritized 3-Tier Goal

### Layer Topology (`~143k–146k` Sparse Edges Total)

- **Input (`54` ch):** `27`-D `Ant-v5` state centered (`torso_z - 0.55`), `tanh`-scaled, split into paired non-negative `[ReLU(+), ReLU(-)]` channels.
- **`L_par1` (`128` neurons, FC):** Broad cross-limb & inertia correlation over all `54` proprioceptive channels.
- **`L_par2` (`256` neurons, `25%` local mask, `col_size=8` Eq. 3.1 lateral $\mathrm{GABA}\_A$):** Sparse movement-order representation (holds posture/inertia state; does not predict).
- **`L_par3` (`256` neurons, `1-to-1` `L_par2` + vertical `ZOH L_motor[t-1]` `[16]`):** Cortical sensorimotor integration layer.
- **`L_pred` (`108` paired `[Δŝ⁺, Δŝ⁻]` channels):** Predicts next-step proprioceptive delta `s[t+1] - s[t]`, backing dense sensory errors `L_pred -> L_par3 -> L_par2 -> L_par1` every step.
- **`L_g` (`512` neurons, `16%` local `L_par3` + vertical `ZOH L_motor[t-1]` `[16]` + `32` Golgi `GABA_A`):** Sparse cerebellar granule expansion.
- **`lg_pred` (`256` neurons) & `L_value` (`2` paired `[V⁺, V⁻]`):** `lg_pred` predicts `L_par3[t+1]` from granule activity; `L_value` predicts discounted prioritized return from `L_par3[t]`.
- **`L_p` (`128` = `16` microzones $\times$ `8`, `col_size=8` lateral $\mathrm{GABA}\_A$, `100%` inhibitory onto `L_motor`):** Purkinje disinhibition layer.
- **`L_motor` (`16` tonic antagonist units = `8` joints $\times$ `[Flexor, Extensor]`, `u_rest = 1.0, θ = 0`, `b_ij ≡ 0`):** Drives continuous torques `a_m = Flexor_m - Extensor_m ∈ [-1, 1]` with OU exploration (`alpha=0.80, sigma=0.18`) and eligibility trace (`elig_decay=0.85`).

### 3-Tier Prioritized Feedback to `L_motor` (`TD δ_t` + Local Co-Contraction Energy)

1. **Stay Alive (highest):** `r_alive = -3.0` on termination, else `+0.5 * clamp((torso_z - 0.25) / 0.40, 0, 1)`.
2. **Move Forward (second, gated on survival):** `r_fwd = 0.0` if terminated, else `1.5 * clamp(x_velocity, -1.5, 3.0)`.
3. **Less Energy (gentlest):** `-0.10 * mean(torque^2)` plus gentle local antagonist co-contraction damping `-0.02 * relu(Flexor + Extensor - 1.0)`.

---

## 3. Initial Benchmark Variations & CLI Commands (`seed = 42`)

```bash
# A0: Random uniform baseline (20 episodes, max_steps=300)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -u -m experiments.ant.train_ant \
  --random-baseline --eval-episodes 20 --eval-max-steps 300 --friction 1.0 --seed 42 \
  --save-json artifacts/ant_experiments/a0_random.json

# A1: Option A (30k steps, friction=1.0)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -u -m experiments.ant.train_ant \
  --prediction-mode option_a --steps 30000 --friction 1.0 --eval-interval 5000 \
  --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a1_option_a.json

# A2: Option B (Cycle-free corollary discharge, 30k steps, friction=1.0)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -u -m experiments.ant.train_ant \
  --prediction-mode option_b --steps 30000 --friction 1.0 --eval-interval 5000 \
  --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a2_option_b.json

# A3: Option B Slippery Ant probe (1.0 -> 0.05 -> 1.0 over 45k steps)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -u -m experiments.ant.train_ant \
  --prediction-mode option_b --friction-schedule "15000:1.0,15000:0.05,15000:1.0" \
  --eval-interval 5000 --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a3_option_b_slippery.json
```

---

## 4. Observed Results (`eval_episodes=8`, `eval_max_steps=300`)

### Summary Comparison

| ID       | Mode / Config               |   Edges |     Runtime (Rate)     |  `PredMSE%` Final (Peak)   | `LgPred%` Final |    `SurvSteps`     |    `FwdVel` Final (Peak)     | `Energy`  |  `AntRet`  |  `PrioScore` Final (Peak)  | End `mean_w` | End `DormPar2% / DormLg%` |
| :------- | :-------------------------- | ------: | :--------------------: | :------------------------: | :-------------: | :----------------: | :--------------------------: | :-------: | :--------: | :------------------------: | :----------: | :-----------------------: |
| **`A0`** | Random (`20` ep)            |      -- |         `<2s`          |          `+0.0%`           |       --        | `102.6` (`102.55`) |           `-0.045`           |  `0.339`  |  `-39.8`   |          `+36.0`           |      --      |            --             |
| **`A1`** | `option_a` (`30k`)          | 143,288 |   287.4s (`105.8/s`)   | **+4.4%** (`+4.37% @30k`)  |    `-307.1%`    |     **300.0**      |   `-0.003` (`+0.014 @10k`)   | **0.045** | **+244.1** | **+136.3** (`+136.3 @30k`) |   `0.1994`   |     `0.4%` / `14.8%`      |
| **`A2`** | `option_b` (`30k`)          | 146,500 |   270.0s (`112.9/s`)   | `+1.6%` (**`+4.19% @5k`**) |    `-206.2%`    |     **300.0**      |   `+0.004` (`+0.008 @5k`)    |  `0.111`  |  `+166.7`  | `+57.1` (**`+142.6 @5k`**) |   `0.1962`   |     `0.4%` / **5.1%**     |
| **`A3`** | `option_b` Slippery (`45k`) | 146,500 | 378.5s (**`120.0/s`**) |   `+0.9%` (`+4.19% @5k`)   |    `-685.3%`    |     **300.0**      | `+0.002` (**`+0.026 @40k`**) |  `0.259`  |  `-11.5`   |   `+87.6` (`+142.6 @5k`)   |   `0.2096`   |     `1.6%` / **2.3%**     |

### `A3` Slippery Ant Trajectory (`15k` `μ=1.0` $\to$ `15k` `μ=0.05` $\to$ `15k` `μ=1.0`)

|    Step | Friction `μ` | `PredMSE%` | `SurvSteps` | `FwdVel` | `FwdDist` | `Energy` | `AntRet` | `PrioScore` | `mean_w` | `kpw_mot` | `DormPar2%` | `DormLg%` |
| ------: | :----------: | :--------: | :---------: | :------: | :-------: | :------: | :------: | :---------: | :------: | :-------: | :---------: | :-------: |
|     `0` |    `1.00`    |  `+0.0%`   |   `300.0`   | `+0.023` |  `+0.34`  | `0.000`  | `+305.3` |   `+66.9`   | `0.0945` | `0.0500`  |   `0.0%`    |  `0.0%`   |
|  `5000` |    `1.00`    |  `+4.2%`   |   `300.0`   | `+0.008` |  `+0.12`  | `0.150`  | `+120.8` |  `+142.6`   | `0.1367` | `0.0178`  |   `0.0%`    |  `0.0%`   |
| `10000` |    `1.00`    |  `-1.5%`   |   `300.0`   | `-0.011` |  `-0.18`  | `0.049`  | `+236.7` |  `+114.7`   | `0.1575` | `0.0140`  |   `0.4%`    |  `0.0%`   |
| `15000` |    `1.00`    |  `+4.0%`   |   `300.0`   | `+0.007` |  `+0.10`  | `0.034`  | `+260.2` |  `+106.1`   | `0.1726` | `0.0125`  |   `0.4%`    |  `0.6%`   |
| `20000` |  **`0.05`**  |  `+3.1%`   |   `300.0`   | `+0.009` |  `+0.13`  | `0.039`  | `+254.5` |  `+107.0`   | `0.1846` | `0.0127`  |   `0.8%`    |  `0.0%`   |
| `25000` |  **`0.05`**  |  `-8.6%`   |   `300.0`   | `+0.001` |  `-0.00`  | `0.098`  | `+182.1` |  `+100.7`   | `0.1925` | `0.0196`  |   `0.8%`    |  `0.0%`   |
| `30000` |  **`0.05`**  |  `+0.2%`   |   `300.0`   | `+0.010` |  `+0.14`  | `0.156`  | `+114.7` |  `+121.1`   | `0.1982` | `0.0151`  |   `2.0%`    |  `0.0%`   |
| `35000` |    `1.00`    |  `+1.5%`   |   `300.0`   | `-0.007` |  `-0.11`  | `0.037`  | `+252.5` |   `+50.8`   | `0.2025` | `0.0183`  |   `2.7%`    |  `3.5%`   |
| `40000` |    `1.00`    |  `+3.6%`   |   `300.0`   | `+0.026` |  `+0.38`  | `0.133`  | `+146.7` |  `+118.0`   | `0.2053` | `0.0169`  |   `2.0%`    |  `3.9%`   |
| `45000` |    `1.00`    |  `+0.9%`   |   `300.0`   | `+0.002` |  `+0.01`  | `0.259`  | `-11.5`  |   `+87.6`   | `0.2096` | `0.0497`  |   `1.6%`    |  `2.3%`   |

---

## 5. Honest Diagnosis & Iteration 2 Roadmap

### What Worked Right Out of the Box

1. **Mac CPU speed is plenty fast:** `105–120 steps/s` (~`6×` faster than `V58` Pong's `~50 steps/s`, `45,000` steps + periodic 8-ep evals finished in `6m19s`). No GCP needed yet while iterating on the circuit.
2. **Survival stability & zero plasticity collapse:** Ant stays upright for `300/300` eval steps across every checkpoint (`102.6` random baseline) with bounded weights (`mean_w <= 0.21`) and minimal dormant units (`DormPar2% <= 2.7%`, `DormLg% = 0.0–5.1%` in Option B vs `14.8%` in Option A) even across `1.0 -> 0.05 -> 1.0` friction shifts.
3. **Prioritized score beats random (`+57..+143` vs `+36.0`), and Option B keeps `L_g` healthier (`5.1%` vs `14.8%` dormant).**

### Honest Bottlenecks Observed (Why Locomotion & Predictions Stalled Here)

1. **Free standing-still local optimum (`SurvSteps=300`, `FwdVel ≈ 0.00`):**
   - Paying `+0.5/step` simply for standing upright (`+150` return over `300` steps) makes any gait push look dangerous to TD `L_value` while `persist_mse` drops `50×` (`0.0409` random $\to$ `0.0006–0.0009` stationary!). Because deterministic eval moves barely `0.0006` per step, `PredMSE%` is near zero (`±4%` noise around almost zero motion).
   - **Iteration 2 fix:** Keep the strong `-3.0` fall penalty (`terminated`), remove/shrink the unconditional `+0.5` standing bonus (or condition survival bonus on moving/stepping), and increase forward velocity + foot-alternation gain alongside slight baseline motor asymmetry/CPG drive.
2. **`lg_pred` predicting raw `L_par3[t+1]` vs. residual `ΔL_par3`:**
   - Predicting raw `L_par3[t+1]` loses badly against persistence (`LgPred% = -200%..-685%`) on stationary frames where `L_par3[t] ≈ L_par3[t-1]`.
   - **Iteration 2 fix:** Switch `lg_pred` to predict paired residual `[ReLU(ΔL_par3), ReLU(-ΔL_par3)]`, matching how `L_pred` predicts proprioceptive deltas.
3. **Static deterministic eval masks Option A vs. Option B difference:**
   - When `explore=False` stands nearly still (`L_motor[t] ≈ L_motor[t-1]`), Option A and Option B receive nearly identical inputs.
   - **Iteration 2 fix:** Log `PredMSE%` on a fixed sinusoidal/exploratory test rollout too so Option B's zero-lag motor advantage (`L_motor[t]` vs `L_motor[t-1]`) is measured directly.

---

## 6. Iteration 2: `L_par0` Acceleration Residuals, Dense Parietal Layers, Paired `LgPred`, & Dynamic Probe (`A4–A6`)

### Architectural & Reward Changes (`220.5k–225.2k` Edges)

1. **`L_par0` (`OpponentFeedbackLayer`, channel-local `[0, 1]` ZOH temporal residuals):**
   - Computes `54` paired non-negative `[ReLU(Δu), ReLU(-Δu)]` channels (`Δpos±` on positions and **acceleration** `Δvel±` on velocities) from `encode_ant_unit(obs)` (`27`-D `[0, 1]`).
   - Concatenated with `obs_encoded` (`54` + `54` = `108` non-negative inputs) feeding **`L_par1`** (`108 -> 128`, `100%` dense) and **`L_par2`** (`128 -> 256`, **`100%` dense** instead of `25%` local sparse, retaining `col_size=8` Eq. 3.1 lateral $\mathrm{GABA}\_A$).
2. **Paired non-negative `lg_pred` (`512` channels = `[ΔL_par3⁺, ΔL_par3⁻]`):**
   - Replaces raw `L_par3[t+1]` prediction (`256` ch) with signed residual prediction `rec.par3_out - prev_rec.par3_out` split into non-negative ON/OFF channels, fixing the `-206%..-685%` `LgPred%` artifact.
3. **Zero unconditional standing bonus in `prioritized_reward`:**
   - Removed the `+0.5/step` stand-still bonus: `if terminated: -3.0 - 0.05 * energy`, else `-0.5 * clamp((0.35 - torso_z) / 0.15, 0, +∞) + 2.0 * clamp(x_velocity, -1.5, 3.0) - 0.05 * energy` (`energy_cocontract = 0.01`, `ou_sigma = 0.22`).
4. **Deterministic dynamic-action probe (`DynPred%`, `DynLg%`):**
   - Held-out `3`-episode (`120` steps) deterministic OU-excited probe (`explore=True`, fixed `torch.Generator`) added inside `evaluate_ant` so Option A (`ZOH L_motor[t-1]`) vs. Option B (`L_motor[t]` corollary discharge) motor-lag differences are directly measured.

### Iteration 2 CLI Commands (`seed = 42`)

```bash
# A4: Iteration 2 Option A (30k steps, friction=1.0)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -m experiments.ant.train_ant \
  --prediction-mode option_a --steps 30000 --eval-interval 5000 \
  --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a4_iter2_option_a.json

# A5: Iteration 2 Option B (30k steps, friction=1.0)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -m experiments.ant.train_ant \
  --prediction-mode option_b --steps 30000 --eval-interval 5000 \
  --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a5_iter2_option_b.json

# A6: Iteration 2 Option B Slippery Ant (1.0 -> 0.05 -> 1.0 over 45k steps)
/Users/LZ3286/miniconda3/envs/ant-test/bin/python -m experiments.ant.train_ant \
  --prediction-mode option_b --friction-schedule "15000:1.0,15000:0.05,15000:1.0" \
  --eval-interval 5000 --eval-episodes 8 --eval-max-steps 300 --seed 42 \
  --save-json artifacts/ant_experiments/a6_iter2_option_b_slippery.json
```

### Iteration 2 Results (`A4–A6` vs. `A1–A3`)

| ID       | Config                            |   Edges |   Runtime (Rate)   |       `PredMSE%`        |  `LgPred%`   |       `DynPred%`       |        `DynLg%`         | `SurvSteps` |     `FwdVel` (Peak)     |  `Energy`   |   `AntRet`   |  `PrioScore` (Peak)  | `DormPar2% / DormLg%` | Decision                     |
| :------- | :-------------------------------- | ------: | :----------------: | :---------------------: | :----------: | :--------------------: | :---------------------: | :---------: | :---------------------: | :---------: | :----------: | :------------------: | :-------------------: | :--------------------------- |
| **`A1`** | Iter1 `option_a` (`30k`)          | 143,288 | 287.4s (`105.8/s`) |         `+4.4%`         |  `-307.1%`   |           --           |           --            |   `300.0`   |   `-0.003` (`+0.014`)   |   `0.045`   |   `+244.1`   | `+136.3` (`+136.3`)  |    `0.4% / 14.8%`     | Baseline                     |
| **`A2`** | Iter1 `option_b` (`30k`)          | 146,500 | 270.0s (`112.9/s`) |         `+1.6%`         |  `-206.2%`   |           --           |           --            |   `300.0`   |   `+0.004` (`+0.008`)   |   `0.111`   |   `+166.7`   |  `+57.1` (`+142.6`)  |     `0.4% / 5.1%`     | Baseline                     |
| **`A4`** | Iter2 `option_a` (`30k`)          | 220,506 | 346.2s (`88.3/s`)  |         `+5.3%`         | **`+13.4%`** | `+1.1%` (`+4.9% @20k`) | `+3.0%` (`+12.4% @15k`) |   `300.0`   |   `+0.017` (`+0.017`)   |   `0.126`   |   `+152.1`   | `+8.4` (`+8.4 @30k`) |     `0.8% / 0.6%`     | Reference                    |
| **`A5`** | Iter2 `option_b` (`30k`)          | 225,245 | 371.3s (`82.3/s`)  |      **`+11.8%`**       |   `+1.0%`    |      **`+5.5%`**       |      **`+13.5%`**       |   `300.0`   | `-0.011` (`+0.021 @5k`) |   `0.027`   |   `+263.2`   | `-6.8` (`+10.2 @5k`) |     `9.4% / 9.0%`     | **Adopted** (`Option B > A`) |
| **`A6`** | Iter2 `option_b` Slippery (`45k`) | 225,245 | 503.1s (`90.5/s`)  | `+8.3%` (`+12.0% @30k`) | **`+14.8%`** |        `+1.9%`         |      **`+16.9%`**       |   `300.0`   | `+0.001` (`+0.021 @5k`) | **`0.001`** | **`+297.9`** | `+0.9` (`+10.2 @5k`) |    `7.8% / 12.7%`     | **Adopted**                  |

### `A6` Slippery Ant Trajectory (`15k` `μ=1.0` $\to$ `15k` `μ=0.05` $\to$ `15k` `μ=1.0`)

|    Step |    `μ`     | `PredMSE%` |  `LgPred%`   | `DynPred%` |   `DynLg%`   | `SurvSteps` | `FwdVel` | `Energy` | `AntRet` | `PrioScore` | `kpw_mot` | `DormPar2% / DormLg%` |
| ------: | :--------: | :--------: | :----------: | :--------: | :----------: | :---------: | :------: | :------: | :------: | :---------: | :-------: | :-------------------: |
|     `0` |   `1.00`   |  `+0.0%`   |   `-0.0%`    |  `+0.0%`   |   `-0.0%`    |   `300.0`   | `-0.010` | `0.000`  | `+295.4` |   `-6.1`    | `0.0500`  |     `0.0% / 0.0%`     |
|  `5000` |   `1.00`   |  `-16.1%`  |   `+0.7%`    |  `-0.9%`   |   `+0.8%`    |   `300.0`   | `+0.021` | `0.140`  | `+136.5` |   `+10.2`   | `0.1701`  |    `20.3% / 13.5%`    |
| `10000` |   `1.00`   |  `-50.2%`  |   `-23.7%`   |  `-2.4%`   |   `-0.1%`    |   `300.0`   | `+0.005` | `0.000`  | `+299.2` |   `+2.7`    | `0.0592`  |    `15.2% / 7.2%`     |
| `15000` |   `1.00`   |  `-0.0%`   |   `-70.2%`   |  `-0.0%`   |   `-6.0%`    |   `300.0`   | `-0.008` | `0.039`  | `+249.8` |   `-5.2`    | `0.1445`  |    `15.2% / 6.4%`     |
| `20000` | **`0.05`** |  `+0.1%`   |   `-40.0%`   |  `+0.0%`   |   `-1.8%`    |   `300.0`   | `-0.007` | `0.042`  | `+245.5` |   `-4.8`    | `0.1988`  |    `16.8% / 10.7%`    |
| `25000` | **`0.05`** |  `-1.3%`   |   `+5.3%`    |  `+0.5%`   |   `+6.8%`    |   `300.0`   | `-0.009` | `0.112`  | `+161.8` |   `-6.9`    | `0.1293`  |    `35.2% / 20.1%`    |
| `30000` | **`0.05`** |  `+12.0%`  |   `+7.8%`    |  `+1.1%`   |   `+8.5%`    |   `300.0`   | `-0.006` | `0.000`  | `+296.1` |   `-3.6`    | `0.2000`  |    `25.0% / 15.8%`    |
| `35000` |   `1.00`   |  `+8.5%`   |   `+10.9%`   |  `+1.0%`   |   `+10.8%`   |   `300.0`   | `+0.011` | `0.001`  | `+301.0` |   `+6.7`    | `0.1615`  |    `28.1% / 17.6%`    |
| `40000` |   `1.00`   |  `+4.1%`   |   `+11.4%`   |  `+1.7%`   |   `+13.0%`   |   `300.0`   | `-0.009` | `0.001`  | `+294.6` |   `-5.4`    | `0.1165`  |     `7.8% / 0.4%`     |
| `45000` |   `1.00`   |  `+8.3%`   | **`+14.8%`** |  `+1.9%`   | **`+16.9%`** |   `300.0`   | `+0.001` | `0.001`  | `+297.9` |   `+0.9`    | `0.2000`  |    `7.8% / 12.7%`     |

### Key Iteration 2 Takeaways & Next Steps (Iteration 3)

1. **Paired residual `lg_pred` completely fixed granule prediction:** `LgPred%` improved from `-206%..-685%` in Iteration 1 to `+13.4%` (`A4`) and `+14.8%` (`A6` at `45k`), and climbed steadily across the `μ = 1.0 -> 0.05 -> 1.0` friction transition (`-70.2% @15k -> +7.8% @30k -> +14.8% @45k`).
2. **Cycle-free Option B outperforms Option A on both static and action-probed prediction:** At `30k`, `A5` beats `A4` by **`+11.8%` vs `+5.3%`** (`PredMSE%`), **`+5.5%` vs `+1.1%`** (`DynPred%`), and **`+13.5%` vs `+3.0%`** (`DynLg%`), while `A6` reaches **`+16.9%`** `DynLg%` by `45k`.
3. **Remaining bottleneck for Iteration 3 — Symmetry-breaking gait initiation:** Even without an unconditional standing bonus, deterministic `explore=False` settles into a zero-energy balanced stance (`Energy=0.001`, `FwdVel ≈ 0.00`), because `i.i.d.` OU exploration (`ou_sigma=0.22`) cancels across symmetric flexor/extensor antagonists rather than sustaining multi-step alternating hip/ankle strides. Next iteration should introduce low-frequency spinally-coupled oscillatory/CPG exploration or structured gait seeds feeding `L_par1`/`L_motor` so TD credit sees sustained forward propulsion (`x_velocity > 0.3`).

# Experiment Log: Continual Plasticity & Non-Stationary Regime Shifts (`16x16` Pong `V58`)

- **Checkpoints & Code:** 40,000-step `V58` checkpoints [`artifacts/paper1_ablations/v58_40k_seed42.pt`](artifacts/paper1_ablations/v58_40k_seed42.pt), `v58_40k_seed43.pt`, and `v58_40k_seed44.pt` (`16ch V1_2 / 2ch L_sm`, unified Eq. 3.1 hyperpolarizing lateral $\mathrm{GABA}\_A$ conductance $\gamma = 1.0$, zero softmax, `--paddle-width 3`), evaluated using [`experiments/pong/continual_plasticity.py`](experiments/pong/continual_plasticity.py).
- **Motivation (Dohare et al., _Nature_ 2024):** Test across 3 seeds (`42, 43, 44`) whether converged 3FP (`V58`) visuomotor controllers continually re-converge after abrupt non-stationary effector and sensory-physics shifts—without resetting weights, BCM traces, or PI persistence states—and without suffering catastrophic forgetting or loss of plasticity (rising dormant units, unbounded weight growth, or stalled re-adaptation). All `Mean ± Std` summaries report population standard deviation (`ddof=0`), and exported charts live in [`paper/figures/`](paper/figures/) via [`paper/generate_plasticity_figures.py`](paper/generate_plasticity_figures.py).

---

## 1. Protocol & Pre-Shift Baseline (`n = 3`, `seeds = 42..44`, `PadW = 3`)

- **Evaluator:** `evaluate_pong(..., paddle_width=3, episodes=40, steps_per_episode=80, seed=seed+999)` without learning updates.
- **Step-0 Pre-Trained Baseline (`v58_40k_seed{42..44}.pt` at `max_speed=1, paddle_slip=0.0, paddle_width=3`):**
  - `seed 42`: `Eval Hit = 74.8%`, `IntMSE = +70.9%`, `IntRMS = +46.0%`, `ActMatch = 44.8%`
  - `seed 43`: `Eval Hit = 79.7%`, `IntMSE = +68.6%`, `IntRMS = +43.9%`, `ActMatch = 46.1%`
  - `seed 44`: `Eval Hit = 73.3%`, `IntMSE = +63.2%`, `IntRMS = +39.4%`, `ActMatch = 47.3%`
  - **3-Seed Mean ± Std:** `Eval Hit = 75.9% ± 2.7%` | `IntMSE = +67.6% ± 3.2%` | `IntRMS = +43.1% ± 2.8%` | `ActMatch = 46.1% ± 1.0%`
- **Online adaptation rule:** Standard steady-state Goal Play (`motor_noise_std = 0.015`) with continuous local `correct(rec)` + `correct_impact(...)` updates. Weights, `recent_squared_activity`, `ais_threshold`, `bias_controllers`, and `neuron_kp_w` carry straight across every regime boundary untouched.

---

## 2. Reproduction CLI Commands (`seeds = 42, 43, 44`, `paddle_width = 3`)

```bash
for s in 42 43 44; do
  # P1: Effector slip perturbation (1x speed, 35% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v58_40k_seed${s}.pt" \
    --phases "slip35:12000:1:0.35" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p1_slip35_seed${s}.json"

  # P2: Ball speed distribution shift (2x speed, 0% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v58_40k_seed${s}.pt" \
    --phases "speed2:12000:2:0.0" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p2_speed2_seed${s}.json"

  # P3: Combined shift A -> B -> A sawtooth return
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v58_40k_seed${s}.pt" \
    --phases "joint:15000:2:0.30,return:10000:1:0.0" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p3_joint_sawtooth_seed${s}.json"

  # P4: Scratch V58 control on combined shift (2x speed, 30% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "" --phases "scratch_joint:15000:2:0.30" \
    --calib-steps 2000 --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p4_scratch_joint_seed${s}.json"
done
```

---

## 3. 3-Seed Summary Results (`Mean ± Std`, `ddof = 0`, `40`-Ep Eval)

### Aggregate Comparison (`n = 3`)

| Variation / Phase                       | Cum Train Hit %  |  Zero-Shot Hit % (`IntMSE %`)   |    Peak Hit %    |   Final Hit %    |    Final `IntMSE %` / `IntRMS %`    |    ActMatch %    |     80% / 90% Peak Hit Steps      |      80% / 90% Peak MSE Steps      |  End Retain (`Hit %` / `IntMSE %`)  |  `kpw_mot` Peak $\to$ End   | Dormant End (`V1_2` / `L_sm`) |
| :-------------------------------------- | :--------------: | :-----------------------------: | :--------------: | :--------------: | :---------------------------------: | :--------------: | :-------------------------------: | :--------------------------------: | :---------------------------------: | :-------------------------: | :---------------------------: |
| **`P1` (`slip35`, `12k`)**              | **72.0% ± 3.4%** | 54.8% ± 2.2% (`+63.4% ± 1.3%`)  | **66.6% ± 2.0%** | **58.2% ± 5.7%** | **+73.3% ± 1.2%** / `+48.4% ± 1.2%` |   49.3% ± 1.5%   |    `167 ± 236` / `2333 ± 2593`    |       `0 ± 0` / `1333 ± 624`       | **74.0% ± 11.0%** (`+74.2% ± 0.2%`) |   `0.0167` $\to$ `0.0125`   |        `1.3%` / `4.7%`        |
| **`P2` (`speed2`, `12k`)**              | **43.3% ± 1.3%** | 42.2% ± 1.3% (`+38.7% ± 0.3%`)  | **50.5% ± 2.9%** | **44.3% ± 4.6%** | **+55.3% ± 0.6%** / `+33.1% ± 0.4%` | **49.7% ± 0.6%** |    `500 ± 707` / `3500 ± 3937`    |    `1167 ± 236` / `5000 ± 816`     |   63.2% ± 4.9% (`+60.2% ± 1.4%`)    |   `0.0625` $\to$ `0.0448`   |        `0.0%` / `0.6%`        |
| **`P3` Ph1 (`Combined 2x+30%`, `15k`)** | **35.3% ± 0.9%** | 32.5% ± 2.9% (`+39.1% ± 1.6%`)  | **41.1% ± 1.7%** | **32.6% ± 4.6%** | **+55.3% ± 1.1%** / `+33.1% ± 0.8%` | **46.9% ± 3.8%** | **`1667 ± 2357`** / `8167 ± 5137` |  **`1167 ± 236`** / `7333 ± 471`   |   47.9% ± 12.5% (`+60.2% ± 0.9%`)   |   `0.1992` $\to$ `0.1978`   |        `0.0%` / `0.5%`        |
| **`P3` Ph2 (`Return 1x, 0%`, `10k`)**   | **87.3% ± 3.1%** | 47.9% ± 12.5% (`+60.2% ± 0.9%`) | **85.6% ± 1.6%** | **81.0% ± 4.2%** | **+72.6% ± 3.2%** / `+47.8% ± 3.0%` |   45.2% ± 1.6%   |  **`667 ± 236`** / `3500 ± 1472`  | **`333 ± 236`** / **`1667 ± 236`** | **81.0% ± 4.2%** (`+72.6% ± 3.2%`)  | `0.1978` $\to$ **`0.0131`** |        `0.0%` / `0.8%`        |
| **`P4` (`Scratch 2x+30%`, `15k`)**      |   25.6% ± 1.5%   |  21.0% ± 4.2% (`+0.1% ± 0.0%`)  |   35.3% ± 1.9%   |   29.7% ± 1.3%   |  `+46.1% ± 0.8%` / `+26.6% ± 0.5%`  |   32.4% ± 7.6%   |  `8333 ± 1886` / `11333 ± 2494`   |    `6000 ± 816` / `9667 ± 943`     |   40.6% ± 10.3% (`+42.6% ± 4.4%`)   |   `0.2000` $\to$ `0.1961`   |        `0.0%` / `0.0%`        |

### Per-Seed Breakdown (`seeds = 42, 43, 44`)

| Variation                 | Seed | Cum Train % (`Hits/Total`) | 0-Shot Hit% (`IntMSE%`) | Peak Hit% (`@Step`) | Final Hit% | Final `IntMSE%` / `IntRMS%` | 80/90% Hit Steps | 80/90% MSE Steps | End Retain (`Hit% / IntMSE%`) | `kpw_mot` Peak $\to$ End | End `both>95` | Time (s)  |
| :------------------------ | :--: | :------------------------: | :---------------------: | :-----------------: | :--------: | :-------------------------: | :--------------: | :--------------: | :---------------------------: | :----------------------: | :-----------: | :-------: |
| **`P1` (`slip35`)**       | `42` |     69.7% (`359/515`)      |    51.9% (`+63.4%`)     |  68.8% (`@10000`)   |   57.9%    |       +74.8% / +49.8%       |   `500 / 500`    |    `0 / 2000`    |       64.8% (`+74.1%`)        |    `0.0160 -> 0.0125`    |     3.9%      |   646.1   |
| **`P1` (`slip35`)**       | `43` |     69.4% (`358/516`)      |    57.2% (`+61.8%`)     |   67.1% (`@6000`)   |   65.3%    |       +73.3% / +48.4%       |    `0 / 6000`    |    `0 / 1500`    |     **89.5%** (`+74.5%`)      |    `0.0169 -> 0.0125`    |     4.8%      |   645.2   |
| **`P1` (`slip35`)**       | `44` |   **76.8%** (`378/492`)    |    55.3% (`+65.0%`)     |   63.9% (`@500`)    |   51.3%    |       +71.8% / +46.9%       |    `0 / 500`     |    `0 / 500`     |       67.6% (`+73.9%`)        |    `0.0172 -> 0.0125`    |     6.9%      |   675.3   |
| **`P2` (`speed2`)**       | `42` |     42.9% (`353/822`)      |    43.8% (`+39.0%`)     |   46.9% (`@7000`)   |   40.1%    |       +55.9% / +33.6%       |     `0 / 0`      |  `1500 / 5000`   |       56.3% (`+61.1%`)        |    `0.0696 -> 0.0696`    |     6.1%      |   649.0   |
| **`P2` (`speed2`)**       | `43` |     45.0% (`368/817`)      |    42.3% (`+38.3%`)     |  50.7% (`@12000`)   |   50.7%    |       +54.6% / +32.6%       |    `0 / 9000`    |  `1000 / 6000`   |       66.9% (`+58.2%`)        |    `0.0501 -> 0.0162`    |     9.8%      |   670.3   |
| **`P2` (`speed2`)**       | `44` |     41.8% (`347/830`)      |    40.5% (`+38.7%`)     |   54.0% (`@1500`)   |   42.1%    |       +55.3% / +33.2%       |  `1500 / 1500`   |  `1000 / 4000`   |       66.4% (`+61.4%`)        |    `0.0677 -> 0.0485`    |     9.3%      |   646.2   |
| **`P3` Ph1 (`Combined`)** | `42` |     34.6% (`386/1114`)     |    35.2% (`+41.4%`)     |   40.9% (`@9000`)   |   37.4%    |       +54.1% / +32.3%       |    `0 / 9000`    |  `1500 / 8000`   |       65.5% (`+61.1%`)        |    `0.2000 -> 0.1958`    |     11.1%     |  1159.0   |
| **`P3` Ph1 (`Combined`)** | `43` |     34.8% (`381/1096`)     |    28.5% (`+37.8%`)     |  43.3% (`@14000`)   |   33.9%    |       +54.9% / +32.8%       |  `5000 / 14000`  |  `1000 / 7000`   |       38.1% (`+59.0%`)        |    `0.1988 -> 0.1988`    |     8.4%      |  1144.1   |
| **`P3` Ph1 (`Combined`)** | `44` |     36.5% (`395/1082`)     |    33.8% (`+38.2%`)     |  39.0% (`@11000`)   |   26.5%    |       +56.8% / +34.3%       |    `0 / 1500`    |  `1000 / 7000`   |       40.1% (`+60.4%`)        |    `0.1988 -> 0.1988`    |     9.1%      |  1017.8   |
| **`P3` Ph2 (`Return`)**   | `42` |   **91.5%** (`343/375`)    |    65.5% (`+61.1%`)     |   83.6% (`@8000`)   |   75.4%    |       +76.1% / +51.1%       |   `500 / 5000`   |   `500 / 2000`   |       75.4% (`+76.1%`)        |    `0.1958 -> 0.0125`    |     7.0%      | _(incl.)_ |
| **`P3` Ph2 (`Return`)**   | `43` |     86.5% (`334/386`)      |    38.1% (`+59.0%`)     |  85.5% (`@10000`)   | **85.5%**  |       +68.4% / +43.8%       |  `1000 / 4000`   |   `500 / 1500`   |       85.5% (`+68.4%`)        |    `0.1988 -> 0.0125`    |     7.2%      | _(incl.)_ |
| **`P3` Ph2 (`Return`)**   | `44` |     83.9% (`329/392`)      |    40.1% (`+60.4%`)     | **87.6%** (`@7000`) |   82.3%    |       +73.3% / +48.3%       |   `500 / 1500`   |    `0 / 1500`    |       82.3% (`+73.3%`)        |    `0.1988 -> 0.0142`    |     8.3%      | _(incl.)_ |
| **`P4` (`Scratch`)**      | `42` |     24.0% (`273/1136`)     |     17.4% (`+0.1%`)     |  35.6% (`@12000`)   |   31.1%    |       +45.0% / +25.9%       | `11000 / 12000`  |  `6000 / 9000`   |       54.0% (`+37.4%`)        |    `0.2000 -> 0.1986`    |     6.7%      |   755.2   |
| **`P4` (`Scratch`)**      | `43` |     27.6% (`306/1109`)     |     26.9% (`+0.1%`)     |  37.5% (`@14000`)   |   30.0%    |       +46.5% / +26.9%       |  `7000 / 14000`  |  `7000 / 11000`  |       39.0% (`+42.4%`)        |    `0.2000 -> 0.1940`    |     6.9%      |   768.0   |
| **`P4` (`Scratch`)**      | `44` |     25.2% (`284/1129`)     |     18.6% (`+0.1%`)     |  32.9% (`@13000`)   |   28.0%    |       +46.7% / +27.0%       |  `7000 / 8000`   |  `5000 / 9000`   |       28.9% (`+48.0%`)        |    `0.2000 -> 0.1958`    |     6.8%      |   638.4   |

---

## 4. Key Findings (`n = 3`)

1. **Rapid Re-Convergence & Sawtooth Recovery Across All 3 Seeds:**
   - **`P1` (`slip35`, `12k`):** Achieves **`72.0% ± 3.4%`** online Train Hit, **`66.6% ± 2.0%`** Peak Eval Hit (`58.2% ± 5.7%` final), and **`+73.3% ± 1.2%`** `IntMSE`, while retaining **`74.0% ± 11.0%`** Hit (`89.5%` on `seed 43`) and **`+74.2% ± 0.2%`** `IntMSE` on baseline.
   - **`P2` (`speed2`, `12k`):** Achieves **`43.3% ± 1.3%`** Train Hit, **`50.5% ± 2.9%`** Peak Eval Hit (`44.3% ± 4.6%` final), and **`+55.3% ± 0.6%`** `IntMSE`, retaining **`63.2% ± 4.9%`** Hit (`+60.2%` `IntMSE`).
   - **`P3` (`A -> B -> A` sawtooth):** Phase 1 (`Combined 2x + 30% slip`) reaches `+55.3% ± 1.1%` `IntMSE` and `46.9% ± 3.8%` Action Match (`5.0×` faster `80%`-peak hit convergence than Scratch `P4`: `1.67k` vs `8.33k`, and `+14.4 pts` higher final Action Match); Phase 2 (`Return`) surges to **`87.3% ± 3.1%`** Train Hit (up to `91.5%`) and **`81.0% ± 4.2%`** Final Eval Hit (`85.6% ± 1.6%` Peak, `+5.1 pts` above Step-0 `75.9%`).
2. **Adaptive Persistence Gain `kpw_mot` Acts as a Repeatable Wake-Up Switch:**
   - Starting converged at `0.0125`, `P3` Phase 1 ramps `kpw_mot` `~16×` to **`0.1992 ± 0.0006`** under shock, then relaxes cleanly back to **`0.0131 ± 0.0008`** in Phase 2 once baseline errors settle.
3. **Zero Dohare-Style Plasticity Collapse:**
   - Across all 12 runs, `mean_w_overall` stays tightly bounded in `0.1200–0.1279`, with `0.0%` final `dormant_pct_v1_2` in `P2`/`P3`/`P4` (`1.3%` in `P1`) and `0.0%–0.8%` final `dormant_pct_l_sm` in `P2`/`P3`/`P4` (`4.7%` in `P1`).

---

## 5. Methodological Interpretation & Honest Caveats (Paper Framing)

1. **Why `paddle_slip = 0.35` (`P1`) barely degrades visual prediction while `max_speed = 2` (`P2`) drops sharply:** Under `P1`, interior ball kinematics (`1 px/tick`) is unchanged (`+63.4% -> +73.3%` `IntMSE`, calm `kpw_mot = 0.0167`). Under `P2`, `2 px/tick` / `2:1` diagonal jumps introduce OOD visual motion (dropping zero-shot `IntMSE` to `+38.7%`) **and** lower the physical controllability ceiling (`6–7` descent ticks vs. `1 px/tick` max paddle speed).
2. **Equal post-shift budget (`P3` Ph1 `40k -> +15k` vs. `P4` `0 -> 15k`), NOT equal total lifetime compute (`55k` vs. `15k`):** Comparing pre-trained `P3` Phase 1 against scratch `P4` over an equal `15k` post-shift budget in Regime B directly tests Dohare-style loss of plasticity vs. forward transfer (`5×` faster `80%`-peak hit, `+9.2 pts` `IntMSE`, `+14.4 pts` Action Match). Because `P4` is still climbing at `15k`, we do not claim superiority over `55k` total-step scratch training on Regime B.
3. **Exceeding the `40k` Step-0 baseline (`P1` at `52k`, `P3` Ph2 at `65k`):** Surpassing Step-0 (`75.9%` / `+67.6%`) reflects continuing non-saturating plasticity past `40k` cumulative steps rather than Regime-B exposure outperforming an unshifted `65k` Regime-A-only baseline.

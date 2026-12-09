# Experiment Log: Continual Plasticity & Non-Stationary Regime Shifts (`16x16` Pong `V59`)

- **Checkpoints & Code:** 40,000-step `V59` checkpoints [`artifacts/paper1_ablations/v59_40k_seed42.pt`](artifacts/paper1_ablations/v59_40k_seed42.pt), `v59_40k_seed43.pt`, and `v59_40k_seed44.pt` (`2ch L_0 [ON, OFF] -> V1_1`, `16ch V1_2 / 2ch L_sm`, unified Eq. 3.1 hyperpolarizing lateral $\mathrm{GABA}\_A$ conductance $\gamma = 1.0$, zero softmax, `--paddle-width 3`), evaluated using [`experiments/pong/continual_plasticity.py`](experiments/pong/continual_plasticity.py).
- **Motivation (Dohare et al., _Nature_ 2024):** Test across 3 seeds (`42, 43, 44`) whether converged 3FP (`V59`) visuomotor controllers continually re-converge after abrupt non-stationary effector and sensory-physics shifts—without resetting weights, BCM traces, or PI persistence states—and without suffering catastrophic forgetting or loss of plasticity (rising dormant units, unbounded weight growth, or stalled re-adaptation). All `Mean ± Std` summaries report population standard deviation (`ddof=0`), and exported charts live in [`paper/figures/`](paper/figures/) via [`paper/generate_plasticity_figures.py`](paper/generate_plasticity_figures.py).

---

## 1. Protocol & Pre-Shift Baseline (`n = 3`, `seeds = 42..44`, `PadW = 3`)

- **Evaluator:** `evaluate_pong(..., paddle_width=3, episodes=40, steps_per_episode=80, seed=seed+999)` without learning updates.
- **Step-0 Pre-Trained Baseline (`v59_40k_seed{42..44}.pt` at `max_speed=1, paddle_slip=0.0, paddle_width=3`):**
  - `seed 42`: `Eval Hit = 77.4%`, `IntMSE = +78.0%`, `IntRMS = +53.1%`, `ActMatch = 47.8%`
  - `seed 43`: `Eval Hit = 64.1%`, `IntMSE = +77.7%`, `IntRMS = +52.7%`, `ActMatch = 45.5%`
  - `seed 44`: `Eval Hit = 70.1%`, `IntMSE = +80.8%`, `IntRMS = +56.2%`, `ActMatch = 47.4%`
  - **3-Seed Mean ± Std:** `Eval Hit = 70.5% ± 5.5%` | `IntMSE = +78.8% ± 1.4%` | `IntRMS = +54.0% ± 1.5%` | `ActMatch = 46.9% ± 1.0%`
- **Online adaptation rule:** Standard steady-state Goal Play (`motor_noise_std = 0.015`) with continuous local `correct(rec)` + `correct_impact(...)` updates. Weights, `recent_squared_activity`, `ais_threshold`, `bias_controllers`, and `neuron_kp_w` carry straight across every regime boundary untouched.

---

## 2. Reproduction CLI Commands (`seeds = 42, 43, 44`, `paddle_width = 3`)

```bash
for s in 42 43 44; do
  # P1: Effector slip perturbation (1x speed, 35% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v59_40k_seed${s}.pt" \
    --phases "slip35:12000:1:0.35" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p1_slip35_seed${s}.json"

  # P2: Ball speed distribution shift (2x speed, 0% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v59_40k_seed${s}.pt" \
    --phases "speed2:12000:2:0.0" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p2_speed2_seed${s}.json"

  # P3: Combined shift A -> B -> A sawtooth return
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "artifacts/paper1_ablations/v59_40k_seed${s}.pt" \
    --phases "joint:15000:2:0.30,return:10000:1:0.0" --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p3_joint_sawtooth_seed${s}.json"

  # P4: Scratch V59 control on combined shift (2x speed, 30% slip)
  python -u -m experiments.pong.continual_plasticity \
    --checkpoint "" --phases "scratch_joint:15000:2:0.30" \
    --calib-steps 2000 --paddle-width 3 --seed "${s}" \
    --save-json "artifacts/continual_plasticity/p4_scratch_joint_seed${s}.json"
done
```

---

## 3. 3-Seed Summary Results (`Mean ± Std`, `ddof = 0`, `40`-Ep Eval)

### Aggregate Comparison (`n = 3`)

| Variation / Phase                       | Cum Train Hit %  |  Zero-Shot Hit % (`IntMSE %`)  |    Peak Hit %    |   Final Hit %    |    Final `IntMSE %` / `IntRMS %`    |    ActMatch %    |    80% / 90% Peak Hit Steps     |    80% / 90% Peak MSE Steps    | End Retain (`Hit %` / `IntMSE %`)  |  `kpw_mot` Peak $\to$ End   | Dormant End (`V1_2` / `L_sm`) |
| :-------------------------------------- | :--------------: | :----------------------------: | :--------------: | :--------------: | :---------------------------------: | :--------------: | :-----------------------------: | :----------------------------: | :--------------------------------: | :-------------------------: | :---------------------------: |
| **`P1` (`slip35`, `12k`)**              | **69.2% ± 3.0%** | 49.7% ± 7.9% (`+77.1% ± 0.9%`) | **65.8% ± 5.0%** | **53.2% ± 2.1%** | **+79.1% ± 1.2%** / `+54.3% ± 1.3%` |   48.7% ± 1.2%   |    `333 ± 236` / `500 ± 408`    |       `0 ± 0` / `0 ± 0`        | **64.0% ± 6.2%** (`+79.9% ± 0.7%`) |   `0.0204` $\to$ `0.0125`   |        `0.0%` / `0.7%`        |
| **`P2` (`speed2`, `12k`)**              | **44.0% ± 3.3%** | 37.0% ± 3.6% (`+47.9% ± 2.0%`) | **54.2% ± 4.6%** | **47.1% ± 4.4%** | **+61.1% ± 1.0%** / `+37.7% ± 0.8%` | **49.5% ± 1.4%** |  `3000 ± 3536` / `8333 ± 2055`  |   `333 ± 236` / `3167 ± 624`   |   67.9% ± 8.3% (`+69.0% ± 0.8%`)   |   `0.0487` $\to$ `0.0334`   |        `0.0%` / `0.2%`        |
| **`P3` Ph1 (`Combined 2x+30%`, `15k`)** | **34.2% ± 1.7%** | 28.0% ± 4.5% (`+47.3% ± 1.6%`) | **40.6% ± 1.4%** | **35.2% ± 2.3%** | **+61.9% ± 0.9%** / `+38.3% ± 0.7%` | **46.0% ± 2.4%** | **`667 ± 471`** / `6667 ± 4497` | **`833 ± 236`** / `4667 ± 943` |   52.1% ± 8.1% (`+67.7% ± 0.9%`)   |   `0.1996` $\to$ `0.1987`   |        `0.0%` / `0.3%`        |
| **`P3` Ph2 (`Return 1x, 0%`, `10k`)**   | **84.6% ± 6.1%** | 52.1% ± 8.1% (`+67.7% ± 0.9%`) | **86.5% ± 3.2%** | **83.4% ± 5.3%** | **+80.7% ± 1.9%** / `+56.1% ± 2.1%` |   44.1% ± 3.5%   |  **`1167 ± 471`** / `1500 ± 0`  | **`0 ± 0`** / **`833 ± 236`**  | **83.4% ± 5.3%** (`+80.7% ± 1.9%`) | `0.1987` $\to$ **`0.0128`** |        `0.0%` / `0.5%`        |
| **`P4` (`Scratch 2x+30%`, `15k`)**      |   30.2% ± 1.0%   | 21.0% ± 4.2% (`+0.1% ± 0.0%`)  |   38.1% ± 2.2%   |   31.7% ± 5.6%   |  `+55.2% ± 0.6%` / `+33.1% ± 0.5%`  |   41.2% ± 6.6%   |  `6667 ± 3300` / `9667 ± 943`   |  `5667 ± 471` / `8333 ± 1247`  |  55.6% ± 14.3% (`+52.0% ± 0.6%`)   |   `0.2000` $\to$ `0.1991`   |        `0.0%` / `0.0%`        |

### Per-Seed Breakdown (`seeds = 42, 43, 44`)

| Variation                 | Seed | Cum Train % (`Hits/Total`) | 0-Shot Hit% (`IntMSE%`) | Peak Hit% (`@Step`)  | Final Hit% | Final `IntMSE%` / `IntRMS%` | 80/90% Hit Steps | 80/90% MSE Steps | End Retain (`Hit% / IntMSE%`) | `kpw_mot` Peak $\to$ End | End `both>95` | Time (s)  |
| :------------------------ | :--: | :------------------------: | :---------------------: | :------------------: | :--------: | :-------------------------: | :--------------: | :--------------: | :---------------------------: | :----------------------: | :-----------: | :-------: |
| **`P1` (`slip35`)**       | `42` |     68.3% (`355/520`)      |    60.7% (`+78.3%`)     |   62.0% (`@1500`)    |   50.3%    |       +80.4% / +55.8%       |     `0 / 0`      |     `0 / 0`      |       67.1% (`+80.6%`)        |    `0.0180 -> 0.0125`    |     6.2%      |   815.3   |
| **`P1` (`slip35`)**       | `43` |     66.1% (`349/528`)      |    45.6% (`+76.0%`)     |   72.9% (`@1000`)    |   55.1%    |       +79.4% / +54.6%       |   `500 / 1000`   |     `0 / 0`      |       55.3% (`+78.9%`)        |    `0.0249 -> 0.0125`    |     15.0%     |   805.4   |
| **`P1` (`slip35`)**       | `44` |   **73.4%** (`369/503`)    |    42.7% (`+76.9%`)     |   62.6% (`@1000`)    |   54.1%    |       +77.6% / +52.7%       |   `500 / 500`    |     `0 / 0`      |       69.6% (`+80.1%`)        |    `0.0182 -> 0.0125`    |     5.5%      |   805.9   |
| **`P2` (`speed2`)**       | `42` |   **47.8%** (`378/791`)    |    41.9% (`+48.1%`)     | **57.4%** (`@11000`) |   42.0%    |       +62.1% / +38.4%       |  `500 / 11000`   |   `500 / 4000`   |       63.9% (`+70.2%`)        |    `0.0237 -> 0.0237`    |     7.2%      |   805.1   |
| **`P2` (`speed2`)**       | `43` |     39.8% (`338/850`)      |    35.6% (`+45.4%`)     |   47.7% (`@11000`)   |   46.6%    |       +59.8% / +36.6%       |   `500 / 6000`   |   `500 / 2500`   |       60.3% (`+68.4%`)        |    `0.0638 -> 0.0638`    |     13.3%     |   806.9   |
| **`P2` (`speed2`)**       | `44` |     44.4% (`362/816`)      |    33.5% (`+50.2%`)     | **57.4%** (`@8000`)  | **52.8%**  |       +61.5% / +38.0%       |  `8000 / 8000`   |    `0 / 3000`    |     **79.4%** (`+68.4%`)      |    `0.0586 -> 0.0126`    |     11.3%     |   806.9   |
| **`P3` Ph1 (`Combined`)** | `42` |     34.0% (`379/1115`)     |    33.1% (`+48.8%`)     |   40.6% (`@5000`)    |   35.5%    |       +60.8% / +37.4%       |    `0 / 4000`    |  `1000 / 4000`   |       63.3% (`+69.0%`)        |    `0.2000 -> 0.1972`    |     13.9%     |  1212.8   |
| **`P3` Ph1 (`Combined`)** | `43` |     36.4% (`402/1105`)     |    28.8% (`+48.1%`)     |   39.0% (`@7000`)    |   32.3%    |       +61.9% / +38.3%       |  `1000 / 3000`   |  `1000 / 6000`   |       48.4% (`+66.9%`)        |    `0.2000 -> 0.2000`    |     24.8%     |  1206.2   |
| **`P3` Ph1 (`Combined`)** | `44` |     32.1% (`360/1120`)     |    22.1% (`+45.1%`)     |   42.3% (`@13000`)   |   37.9%    |       +63.0% / +39.2%       |  `1000 / 13000`  |   `500 / 4000`   |       44.4% (`+67.2%`)        |    `0.1989 -> 0.1988`    |     10.8%     |  1206.9   |
| **`P3` Ph2 (`Return`)**   | `42` |   **93.0%** (`346/372`)    |    63.3% (`+69.0%`)     | **89.5%** (`@8000`)  | **87.3%**  |       +78.1% / +53.2%       |  `1500 / 1500`   |    `0 / 500`     |       87.3% (`+78.1%`)        |    `0.1972 -> 0.0125`    |     10.0%     | _(incl.)_ |
| **`P3` Ph2 (`Return`)**   | `43` |     78.5% (`318/405`)      |    48.4% (`+66.9%`)     |   82.0% (`@8000`)    |   76.0%    |       +82.3% / +57.9%       |  `1500 / 1500`   |    `0 / 1000`    |       76.0% (`+82.3%`)        |    `0.2000 -> 0.0133`    |     22.7%     | _(incl.)_ |
| **`P3` Ph2 (`Return`)**   | `44` |     82.3% (`326/396`)      |    44.4% (`+67.2%`)     |   88.1% (`@1500`)    |   87.0%    |       +81.7% / +57.2%       |   `500 / 1500`   |    `0 / 1000`    |       87.0% (`+81.7%`)        |    `0.1988 -> 0.0125`    |     7.9%      | _(incl.)_ |
| **`P4` (`Scratch`)**      | `42` |     30.8% (`342/1109`)     |     17.4% (`+0.1%`)     |   35.2% (`@9000`)    |   28.6%    |       +54.5% / +32.5%       |  `3000 / 9000`   |  `5000 / 8000`   |       40.9% (`+52.1%`)        |    `0.2000 -> 0.2000`    |     7.0%      |   874.9   |
| **`P4` (`Scratch`)**      | `43` |     28.7% (`323/1125`)     |     26.9% (`+0.1%`)     |   40.5% (`@11000`)   |   39.6%    |       +56.0% / +33.7%       | `11000 / 11000`  |  `6000 / 10000`  |       75.0% (`+51.3%`)        |    `0.2000 -> 0.1985`    |     5.6%      |   868.8   |
| **`P4` (`Scratch`)**      | `44` |     31.0% (`340/1098`)     |     18.6% (`+0.1%`)     |   38.6% (`@9000`)    |   27.0%    |       +55.2% / +33.1%       |  `6000 / 9000`   |  `6000 / 7000`   |       51.0% (`+52.7%`)        |    `0.2000 -> 0.1989`    |     7.2%      |   883.4   |

---

## 4. Key Findings (`n = 3`)

1. **Rapid Re-Convergence & Sawtooth Recovery Across All 3 Seeds:**
   - **`P1` (`slip35`, `12k`):** Achieves **`69.2% ± 3.0%`** online Train Hit, **`65.8% ± 5.0%`** Peak Eval Hit (`53.2% ± 2.1%` final), and **`+79.1% ± 1.2%`** `IntMSE`, while retaining **`64.0% ± 6.2%`** Hit and **`+79.9% ± 0.7%`** `IntMSE` on baseline.
   - **`P2` (`speed2`, `12k`):** Achieves **`44.0% ± 3.3%`** Train Hit, **`54.2% ± 4.6%`** Peak Eval Hit (`47.1% ± 4.4%` final), and **`+61.1% ± 1.0%`** `IntMSE` (`80%` peak `IntMSE` in `333 ± 236` steps), retaining **`67.9% ± 8.3%`** Hit (`+69.0% ± 0.8%` `IntMSE`).
   - **`P3` (`A -> B -> A` sawtooth):** Phase 1 (`Combined 2x + 30% slip`) reaches `+61.9% ± 0.9%` `IntMSE` (`+6.7 pts` over Scratch `P4`'s `+55.2% ± 0.6%`) and `46.0% ± 2.4%` Action Match (**`10.0×`** faster `80%`-peak hit convergence than Scratch `P4`: `0.67k` vs `6.67k`, and `6.8×` faster `80%`-peak `IntMSE`: `0.83k` vs `5.67k`); Phase 2 (`Return`) surges to **`84.6% ± 6.1%`** Train Hit (up to **`93.0%`** on seed 42) and **`83.4% ± 5.3%`** Final Eval Hit (**`86.5% ± 3.2%`** Peak, **`+12.9 pts`** above Step-0 `70.5%`, and **`+80.7% ± 1.9%`** `IntMSE`).
2. **Adaptive Persistence Gain `kpw_mot` Acts as a Repeatable Wake-Up Switch:**
   - Starting converged near `0.0134`, `P3` Phase 1 ramps `kpw_mot` `~15×` to **`0.1996 ± 0.0005`** under shock, then relaxes cleanly back to **`0.0128 ± 0.0004`** in Phase 2 once baseline errors settle.
3. **Zero Dohare-Style Plasticity Collapse:**
   - Across all 12 runs, `mean_w_overall` stays tightly bounded in `0.1188–0.1428`, with `0.0%` final `dormant_pct_v1_2` in every protocol and `0.0%–0.7%` final `dormant_pct_l_sm`.

---

## 5. Methodological Interpretation & Honest Caveats (Paper Framing)

1. **Why `paddle_slip = 0.35` (`P1`) barely degrades visual prediction while `max_speed = 2` (`P2`) drops sharply:** Under `P1`, interior ball kinematics (`1 px/tick`) is unchanged (`+77.1% -> +79.1%` `IntMSE`, calm `kpw_mot` peak `0.0204`). Under `P2`, `2 px/tick` / `2:1` diagonal jumps introduce OOD visual motion (dropping zero-shot `IntMSE` to `+47.9%`) **and** lower the physical controllability ceiling (`6–7` descent ticks vs. `1 px/tick` max paddle speed).
2. **Equal post-shift budget (`P3` Ph1 `40k -> +15k` vs. `P4` `0 -> 15k`), NOT equal total lifetime compute (`55k` vs. `15k`):** Comparing pre-trained `P3` Phase 1 against scratch `P4` over an equal `15k` post-shift budget in Regime B directly tests Dohare-style loss of plasticity vs. forward transfer (`10.0×` faster `80%`-peak hit, `+6.7 pts` `IntMSE`, `+4.7 pts` Action Match). Because `P4` is still climbing at `15k`, we do not claim superiority over `55k` total-step scratch training on Regime B.
3. **Exceeding the `40k` Step-0 baseline (`P3` Ph2 at `65k`):** Surpassing Step-0 (`70.5%` / `+78.8%`) reflects continuing non-saturating plasticity past `40k` cumulative steps rather than Regime-B exposure outperforming an unshifted `65k` Regime-A-only baseline.

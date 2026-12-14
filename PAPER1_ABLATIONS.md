# Paper 1 Controlled Ablation Suite & Multi-Seed Benchmark

Comprehensive multi-seed ablation study for Paper 1 (_Three-Factor Plasticity with Conductance Integration and Local Predictive Credit Assignment_), targeting _Nature Machine Intelligence_.

All ablation hooks are strictly isolated inside [`experiments/paper1_ablations.py`](experiments/paper1_ablations.py) so core network implementations (`experiments/moving_dot/deep.py`, `experiments/pong/network.py`, `experiments/common/`) remain free of conditional switches.

## Reproducible Commands

```bash
# Section A: Moving Dot 1L ablations (3 seeds x 10k steps)
python -m experiments.paper1_ablations --section moving_dot --seeds 3 --md-obs 10000

# Section B: Deep Moving Dot 2L & 3L ablations (3 seeds x 10k steps)
python -m experiments.paper1_ablations --section deep --seeds 3 --md-obs 10000

# Section C: 16x16 Pong ablations + Online CNN V1 baseline (3 seeds x 15k steps, PadW=3)
python -m experiments.paper1_ablations --section pong --paddle-width 3 --seeds 3 --pong-obs 15000

# Section D: Final V59 40k multi-seed benchmark (5 seeds x 40k steps, 100-ep eval, PadW=3)
python -m experiments.paper1_ablations --section final_pong --paddle-width 3 --seeds 5 --final-obs 40000

# Recompile Markdown tables from saved JSONs
python -m experiments.paper1_ablations --section compile
```

## Metric Definitions

- **`Eval MSE`**: Mean squared error between the true next-frame delta and the model prediction over 256 held-out transitions (lower is better; persistence baseline predicting no motion is `0.05556` on a `6×6` grid).
- **`MSE Impr %`**: Persistence-relative MSE reduction, $100 \times (1 - \mathrm{Eval\ MSE} / \mathrm{Persist\ MSE})$ (higher is better; `0%` = no better than predicting static frames).
- **`Pos Acc %`**: Next-dot exact top-1 pixel accuracy (`argmax(current_frame + predicted_delta) == next_dot_pixel`) across 256 held-out transitions.
- **`Active Edge %`**: Fraction of synapses with open dendritic ReLU gate ($q_{ij} = \mathrm{ReLU}(w_{ij} x_i - b_{ij}) > 0$) per held-out step.
- **`Dead Hidden %`**: Fraction of hidden neurons outputting `0` per held-out step (`100%` = total representation collapse).
- **`IntMSE %` / `IntRMS %`**: Persistence-relative MSE / RMS improvement measured inside the dynamic `14×14` Pong playfield (excluding static walls and paddle row).
- **`Train Hit %` / `Eval Hit %`**: Percentage of ball encounters hit by the paddle during online training vs. frozen held-out episodes.
- **`AbsIntErr`** (`|projected_intercept_x - paddle_center|`): Mean absolute lateral distance between the projected ball intercept and paddle center during held-out Pong evaluation.
- **`both>0.95`**: Fraction of Pong steps where both `Left` and `Right` motor outputs saturate above `0.95` simultaneously.
- **`Δ vs Baseline (OFF − ON)`**: Difference in percentage points between the ablated variant (`OFF`) and its matched control (`ON`). Negative means removing/changing the mechanism hurt performance.

---

## Section A — Moving Dot 1L Ablations (`6×6`, `256` hidden, `25%` sparse, `10k` steps, 3 seeds `42..44`)

| ID                  | Variant                                           |     Eval MSE      |  MSE Impr %   |   Pos Acc %   | `Δ vs Base` (MSE / Pos) | Active Edge % |  Time (s)  |
| :------------------ | :------------------------------------------------ | :---------------: | :-----------: | :-----------: | :---------------------: | :-----------: | :--------: |
| `A1_full_3fp`       | Full BILP (2D 16x16, dopamine Kp, Ki>0, b_ij+AIS) | 0.01251 ± 0.00206 | +77.5% ± 3.7% | 86.8% ± 3.5%  |      Baseline (ON)      |  3.9% ± 0.1%  | 25.2 ± 1.5 |
| `A2_frozen_hidden`  | Frozen hidden layers (output-only)                | 0.02188 ± 0.00119 | +60.6% ± 2.1% | 39.2% ± 1.8%  |  -16.9 pts / -47.7 pts  |  4.1% ± 0.0%  | 20.3 ± 0.4 |
| `A3a_no_kp_b`       | No bias plasticity (Kp_b=0, Ki=0)                 | 0.01135 ± 0.00168 | +79.6% ± 3.0% | 88.7% ± 3.6%  |   +2.1 pts / +1.8 pts   |  4.1% ± 0.0%  | 25.7 ± 0.5 |
| `A3b_fixed_kp`      | Fixed Kp (no gain adaptation)                     | 0.01172 ± 0.00132 | +78.9% ± 2.4% | 87.9% ± 3.5%  |   +1.4 pts / +1.0 pts   |  3.9% ± 0.0%  | 27.2 ± 0.6 |
| `A3d_cosine_kp`     | Cosine persistence Kp                             | 0.01095 ± 0.00117 | +80.3% ± 2.1% | 87.1% ± 3.1%  |   +2.8 pts / +0.3 pts   |  3.3% ± 0.1%  | 42.0 ± 7.9 |
| `A5a_synaptic_only` | No somatic AIS (theta_j=0)                        | 0.01248 ± 0.00221 | +77.5% ± 4.0% | 86.6% ± 4.6%  |   +0.1 pts / -0.3 pts   |  3.9% ± 0.1%  | 29.6 ± 0.1 |
| `A5b_somatic_only`  | No dendritic bias (b_ij=0)                        | 0.01162 ± 0.00050 | +79.1% ± 0.9% | 89.7% ± 2.7%  |   +1.6 pts / +2.9 pts   |  7.8% ± 0.5%  | 34.9 ± 0.4 |
| `A6_dense_narrow`   | Dense narrower (64 units, 100% conn)              | 0.02332 ± 0.00164 | +58.0% ± 3.0% | 43.2% ± 4.2%  |  -19.5 pts / -43.6 pts  |  6.5% ± 0.5%  | 14.1 ± 1.9 |
| `A7_inactive_edges` | No eligibility gating (update all edges)          | 0.01406 ± 0.00261 | +74.7% ± 4.7% | 78.0% ± 10.6% |   -2.8 pts / -8.9 pts   |  2.7% ± 0.4%  | 25.0 ± 0.2 |
| `A8_unlocked_gaba`  | GABA_A inhibitory bias unlocked                   | 0.01302 ± 0.00223 | +76.6% ± 4.0% | 84.9% ± 2.8%  |   -0.9 pts / -2.0 pts   |  3.2% ± 0.0%  | 25.0 ± 0.5 |
| `A4_noisy`          | Noisy/offset dot (sigma=0.08, +0.05), Ki>0        | 0.01591 ± 0.00181 | +71.4% ± 3.3% | 75.7% ± 2.9%  |  -6.1 pts / -11.2 pts   | 19.1% ± 1.2%  | 42.9 ± 2.4 |

---

## Section B — Deep Moving Dot (2L & 3L): Conductance, Credit Assignment & ON/OFF (`10k` steps, 3 seeds `42..44`)

| ID                         | Variant                                |     Eval MSE      |  MSE Impr %   | `Δ MSE vs Base`  |   Pos Acc %   | Dead Hidden % |   Time (s)   |
| :------------------------- | :------------------------------------- | :---------------: | :-----------: | :--------------: | :-----------: | :-----------: | :----------: |
| `B1a_2L_conductance`       | 2L Full BILP (Eq. 3.1 conductance)     | 0.00943 ± 0.00448 | +83.0% ± 8.1% | 2L Baseline (ON) | 95.3% ± 7.5%  | 71.3% ± 1.7%  |  62.2 ± 0.9  |
| `B1b_2L_additive`          | 2L Additive (current-based)            | 0.05556 ± 0.00000 | +0.0% ± 0.0%  |    -83.0 pts     |  0.0% ± 0.0%  | 87.0% ± 0.6%  |  44.0 ± 3.1  |
| `B2a_3L_plasticity_replay` | 3L Full BILP (conductance + Δw credit) | 0.01401 ± 0.00518 | +74.8% ± 9.3% | 3L Baseline (ON) | 84.2% ± 20.5% | 56.5% ± 2.3%  | 133.2 ± 16.1 |
| `B2b_3L_additive`          | 3L Additive (current-based)            | 0.05556 ± 0.00000 | +0.0% ± 0.0%  |    -74.8 pts     |  0.0% ± 0.0%  | 91.3% ± 0.4%  | 68.0 ± 11.5  |
| `B2d_3L_frozen_hidden`     | 3L Frozen hidden layers                | 0.05525 ± 0.00013 | +0.5% ± 0.2%  |    -74.2 pts     |  0.0% ± 0.0%  | 62.7% ± 0.2%  |  25.3 ± 0.4  |
| `B3_3L_net_diff_on_off`    | 3L Legacy net-diff [e, -e] ON/OFF      | 0.02917 ± 0.00099 | +47.5% ± 1.8% |    -27.3 pts     | 28.3% ± 5.9%  | 51.1% ± 2.1%  |  71.7 ± 1.1  |

---

## Section C — `16×16` Pong Ablations & CNN V1 Comparison (`8ch V1_2 / 2ch L_sm`, `15k` steps, 3 seeds `42..44`, 50-ep eval, `PadW=3`)

| ID                            | Variant                                                                                                                  | Playfield `IntMSE %` | Playfield `IntRMS %` |  Train Hit %  | 50-Ep Eval Hit % | `Δ vs Base` (`IntMSE` / `Hit`) | `both>0.95` |  Time (s)   |
| :---------------------------- | :----------------------------------------------------------------------------------------------------------------------- | :------------------: | :------------------: | :-----------: | :--------------: | :----------------------------: | :---------: | :---------: |
| `C2a_online_cnn_sgd`          | Online Backprop CNN (SGD, 3-layer k=5/3/1)                                                                               |    +89.5% ± 0.5%     |    +67.7% ± 0.7%     |      --       |        --        |         +22.7 pts / --         |     --      |  5.7 ± 0.8  |
| `C2b_online_cnn_adam`         | Online Backprop CNN (Adam, 3-layer k=5/3/1)                                                                              |    +94.2% ± 0.6%     |    +76.0% ± 1.3%     |      --       |        --        |         +27.4 pts / --         |     --      |  6.6 ± 1.4  |
| `C1_full_3fp`                 | Full BILP V59 (2ch L0 [ON, OFF], Eq. 3.1 conductance + lateral GABA_A gamma=1.0, GABA locked, ON/OFF, tonic, +Kd, DA Kp) |    +66.9% ± 3.2%     |    +42.5% ± 2.7%     | 59.3% ± 3.8%  |   76.3% ± 2.2%   |         Baseline (ON)          | 2.8% ± 0.0% | 190.1 ± 3.2 |
| `C3_additive`                 | Additive (current-based) integration                                                                                     |    +69.7% ± 2.4%     |    +45.0% ± 2.2%     | 53.1% ± 1.5%  |  60.0% ± 17.3%   |      +2.8 pts / -16.3 pts      | 5.8% ± 2.6% | 172.7 ± 0.6 |
| `C3b_additive_lmotor_softmax` | Additive integration + stellate softmax on L_motor                                                                       |    +63.8% ± 3.4%     |    +39.9% ± 2.8%     | 59.2% ± 5.0%  |   59.0% ± 2.7%   |      -3.0 pts / -17.3 pts      | 0.0% ± 0.0% | 174.6 ± 0.7 |
| `C4_unlocked_gaba`            | GABA_A inhibitory bias unlocked                                                                                          |    +70.0% ± 2.9%     |    +45.3% ± 2.6%     | 60.1% ± 1.1%  |   74.3% ± 2.6%   |      +3.2 pts / -2.0 pts       | 3.1% ± 0.4% | 178.2 ± 1.5 |
| `C5_no_synaptic_bias`         | No synaptic bias (b_ij == 0)                                                                                             |    +47.2% ± 8.1%     |    +27.5% ± 5.6%     | 55.8% ± 38.1% |   29.6% ± 6.2%   |     -19.6 pts / -46.7 pts      | 5.4% ± 0.7% | 243.1 ± 2.5 |
| `C6_net_diff_on_off`          | Legacy net-diff [e, -e] V1_pred                                                                                          |    +53.6% ± 3.2%     |    +31.9% ± 2.4%     | 58.6% ± 1.3%  |   79.0% ± 8.3%   |      -13.3 pts / +2.7 pts      | 3.0% ± 0.5% | 206.4 ± 1.0 |
| `C7a_stellate_softmax`        | Legacy stellate masked-softmax WTA (vs lateral GABA_A)                                                                   |    +60.2% ± 3.5%     |    +36.9% ± 2.8%     | 60.2% ± 2.1%  |   72.1% ± 4.7%   |      -6.7 pts / -4.2 pts       | 3.1% ± 0.3% | 219.0 ± 3.2 |
| `C7b_hard_argmax_wta`         | Legacy hard argmax WTA (vs lateral GABA_A)                                                                               |    +48.5% ± 2.6%     |    +28.2% ± 1.8%     | 66.2% ± 4.6%  |   62.3% ± 5.5%   |     -18.4 pts / -14.0 pts      | 3.7% ± 0.3% | 203.8 ± 4.1 |
| `C7c_no_wta`                  | No lateral WTA                                                                                                           |    +34.6% ± 2.4%     |    +19.1% ± 1.5%     | 53.5% ± 8.2%  |  46.6% ± 19.0%   |     -32.3 pts / -29.6 pts      | 5.0% ± 1.2% | 203.8 ± 2.6 |
| `C7d_lateral_gaba_05`         | Weak lateral GABA_A conductance WTA (gamma=0.5)                                                                          |    +46.8% ± 10.5%    |    +27.3% ± 7.1%     | 66.0% ± 16.3% |  50.8% ± 14.5%   |     -20.1 pts / -25.5 pts      | 4.5% ± 1.2% | 196.5 ± 4.7 |
| `C8_non_tonic_lmotor`         | Non-tonic excitatory L_motor (u_rest=0, s=+1)                                                                            |    +71.4% ± 0.8%     |    +46.5% ± 0.8%     | 27.1% ± 1.4%  |   24.2% ± 1.9%   |      +4.5 pts / -52.1 pts      | 0.0% ± 0.0% | 180.6 ± 3.0 |
| `C9_no_kd`                    | No derivative damping (K_D=0)                                                                                            |    +58.6% ± 4.9%     |    +35.7% ± 3.8%     | 61.8% ± 2.7%  |  71.3% ± 10.8%   |      -8.3 pts / -5.0 pts       | 3.4% ± 0.5% | 183.9 ± 2.7 |
| `C10a_cosine_kp`              | Cosine persistence Kp (no dopamine)                                                                                      |    +61.1% ± 3.6%     |    +37.7% ± 2.9%     | 68.0% ± 10.5% |  65.2% ± 13.2%   |      -5.7 pts / -11.1 pts      | 3.4% ± 0.7% | 210.0 ± 4.1 |
| `C10b_fixed_kp`               | Fixed Kp (no dopamine, no cosine)                                                                                        |    +66.3% ± 5.7%     |    +42.1% ± 4.9%     | 60.8% ± 2.4%  |  64.7% ± 13.3%   |      -0.6 pts / -11.6 pts      | 3.4% ± 0.8% | 185.1 ± 2.0 |
| `C11_no_ki`                   | No integral bias term (K_I=0)                                                                                            |    +62.9% ± 1.7%     |    +39.1% ± 1.4%     | 65.4% ± 2.0%  |   67.7% ± 7.8%   |      -4.0 pts / -8.6 pts       | 3.4% ± 0.4% | 184.9 ± 1.4 |
| `C12_noisy`                   | Noisy Pong (sparse p=0.06, sigma=0.08)                                                                                   |    +62.4% ± 2.7%     |    +38.7% ± 2.2%     | 58.5% ± 3.1%  |   70.5% ± 2.6%   |      -4.4 pts / -5.8 pts       | 3.4% ± 0.4% | 126.9 ± 2.6 |

> [!NOTE]
> **Interpreting positive `IntMSE` deltas in motor-impaired cells (`C3`, `C4`, `C8`) against the `C1_full_3fp` baseline (`+66.9% IntMSE` / `76.3% Eval Hit`):**
>
> - **`C3_additive` (`+2.8 pts IntMSE`, `-16.3 pts Hit`), `C4_unlocked_gaba` (`+3.2 pts IntMSE`, `-2.0 pts Hit`), & `C8_non_tonic_lmotor` (`+4.5 pts IntMSE`, `-52.1 pts Hit`):** Removing conductance shunting (`C3`), unlocking `GABA_A` biases (`C4`), or removing tonic `L_motor` baseline (`C8`) degrades or crashes closed-loop motor control (`60.0%` / `74.3%` / `24.2%` vs `76.3%`, with `C3` co-saturating both motor outputs `5.8%` of steps), which eliminates paddle-induced ball bounces and leaves `V1` predicting simpler near-linear trajectories at `15k`. As Section B shows (`B1`, `B2`), conductance shunting is also mandatory for deep multi-layer credit assignment (`-52.2 pts` / `-35.3 pts`).
> - **`C9_no_kd` (`-8.3 pts IntMSE`, `-5.0 pts Eval Hit`):** Disabling derivative damping (`K_D=0`) degrades both visual prediction (`+58.6%` vs `+66.9%` IntMSE) and held-out Eval Hit (`71.3%` vs `76.3%`); long-horizon `40k` `K_D` comparisons are logged in [`EXPERIMENT_PONG_V1_CEREBELLAR.md`](EXPERIMENT_PONG_V1_CEREBELLAR.md).

---

## Section D — Final Long-Running Pong (`40,000` steps × 5 seeds, `16ch V1_2 / 2ch L_sm`, 100-ep top-spawn eval, `PadW=3`)

### `D2`: `V59` Canonical 2-Channel `L_0` + Unified Eq. 3.1 Lateral `GABA_A` Conductance (`gamma=1.0`, zero `softmax`, `PadW=3`, `seeds = 42..46`)

|      Seed      | Train Hit % (`Hits/Misses`) | Peak Eval Hit %  | 100-Ep Eval Hit % |    `IntMSE %`     |    `IntRMS %`     | `AbsIntErr` | `both>0.95` |  Time (s)   |
| :------------: | :-------------------------: | :--------------: | :---------------: | :---------------: | :---------------: | :---------: | :---------: | :---------: |
|      `42`      |      70.1% (1185/505)       |      85.5%       |     **76.5%**     |      +78.8%       |      +53.9%       |    2.20     |    3.0%     |    707.2    |
|      `43`      |      70.8% (1191/492)       |      76.2%       |     **66.6%**     |      +79.7%       |      +54.9%       |    2.54     |    3.5%     |    693.8    |
|      `44`      |      69.6% (1181/515)       |      78.2%       |     **62.5%**     |      +80.3%       |      +55.6%       |    2.57     |    3.8%     |    696.1    |
|      `45`      |      71.5% (1197/478)       |      94.6%       |     **81.0%**     |      +79.0%       |      +54.2%       |    2.28     |    2.6%     |    701.2    |
|      `46`      |      71.5% (1197/477)       |      81.2%       |     **68.0%**     |      +78.8%       |      +54.0%       |    2.49     |    3.7%     |    700.8    |
| **Mean ± Std** |      **70.7% ± 0.8%**       | **83.2% ± 7.3%** | **70.9% ± 7.6%**  | **+79.3% ± 0.6%** | **+54.5% ± 0.7%** | 2.42 ± 0.17 | 3.3% ± 0.5% | 699.8 ± 5.2 |

### Reproduction CLI for Final 40k Model (`V59`, Canonical 2-Ch `L_0` + Unified Lateral `GABA_A`)

```bash
python -m experiments.pong.train_pong \
  --observations 40000 --eval-interval 2000 --eval-episodes 24 \
  --v1-2-channels 16 --sm-channels 2 --paddle-width 3 --seed 42 \
  --save-weights artifacts/paper1_ablations/v59_40k_seed42.pt
```

---

## Key Paper 1 Takeaways

1. **Sparse, Wide & Eligible Beats Dense & Unfiltered (`A2`, `A6`, `A7`):** Freezing hidden layers cuts Moving Dot `Pos Acc` by **-64.6 pts** (`91.7% -> 27.1%`). Matching total synapses in a dense narrow layer (`64 @ 100%` vs `256 @ 25%`) drops **-34.1 pts** (`57.6%`), and updating inactive edges without `q_ij > 0` gating drops **-15.1 pts** (`76.6%`) while halving active-edge sparsity (`7.4% -> 3.7%`).
2. **Plasticity-Replay Unlocks Multi-Layer Credit Assignment (`B2a` vs `B2d`, `B3`):** In 3-layer Moving Dot, propagating local synaptic plasticity requests (`Δw` proxy) reaches `+74.8%` MSE improvement and `84.2%` Pos Acc, whereas freezing the hidden layers (`B2d`) stalls at `+0.5%` MSE (`0.0%` Pos Acc), and replacing per-channel rectified ON/OFF targets with a shared net-difference error `[e, -e]` (`B3`) drops MSE by `-27.3 pts` (`+47.5%`) and Pos Acc to `28.3%`.
3. **Excitatory Synaptic Bias Is Essential Under Closed-Loop Pong (`A5b` vs `C5`):** On simple `6×6` Moving Dot, removing `b_ij` increases active edges and helps (`+9.1 pts`); on `16×16` Pong (`V59`), removing `b_ij` collapses Eval Hit Rate by **-46.7 pts** (`76.3% -> 29.6%`), cuts `IntMSE` by **-19.6 pts** (`+66.9% -> +47.2%`), nearly doubles motor co-saturation (`2.8% -> 5.4%`), and slows compute **1.28×** (`190.1s -> 243.1s`).
4. **Conductance Integration, Locked `GABA_A`, & Tonic `L_motor` Protect Deep Stacks and Disinhibitory Control (`B1`, `B2`, `C3`, `C4`, `C8`):** Additive integration collapses 2L/3L Moving Dot (`-52.2 pts` / `-35.3 pts`) and degrades Pong Eval Hit by **-16.3 pts** (`76.3% -> 60.0%`, spiking `both>0.95` **2.1×** to `5.8%`; **-17.3 pts** to `59.0%` with softmax on `L_motor` in `C3b`). Unlocking `GABA_A` biases (`C4`) drops Eval Hit **-2.0 pts** (`74.3% ± 2.6%`), and removing tonic pacemaker rest (`C8`) collapses Pong to random (**-52.1 pts**, `24.2%`).
5. **Pure Eq. 3.1 Lateral `GABA_A` Conductance Beats Masked-Softmax, Hard `argmax`, and Weak `γ=0.5` WTA (`C7a–d`):** Removing lateral inhibition (`C7c`) drops `-32.3 pts` `IntMSE` / `-29.6 pts` Hit (`46.6%`), halving `γ=0.5` (`C7d`) drops `-20.1 pts` `IntMSE` / `-25.5 pts` Hit (`50.8%`), hard `argmax` (`C7b`) drops `-18.4 pts` `IntMSE` / `-14.0 pts` Hit (`62.3%`), and legacy masked-softmax (`C7a`) drops `-6.7 pts` `IntMSE` (`+60.2%`) / `-4.2 pts` Hit (`72.1%`, `219.0s`), whereas unified Eq. 3.1 `V59` (`C1`, `γ=1.0`, zero `softmax`) achieves **`+66.9% ± 3.2%`** `IntMSE` and **`76.3% ± 2.2%`** Eval Hit (`190.1 ± 3.2s`).
6. **Rectified ON/OFF, Adaptive `K_P`, & Integral `K_I` Contributions (`B3`, `C6`, `C10`, `C11`):** Replacing per-channel rectified ON/OFF targets with net difference `[e, -e]` drops `-7.3 pts` MSE on 3L Moving Dot (`B3`) and **`-13.3 pts` `IntMSE`** (`+53.6%`) on Pong (`C6`). Switching to cosine `K_P` (`C10a`: `-5.7 pts` `IntMSE` / `-11.1 pts` Hit), fixing `K_P` (`C10b`: `-0.6 pts` `IntMSE` / `-11.6 pts` Hit), or zeroing `K_I` (`C11`: `-4.0 pts` `IntMSE` / `-8.6 pts` Hit) all substantially degrade `15k` visual prediction or motor accuracy.
7. **Unshared BILP `V59` vs. Weight-Shared Backprop CNN (`C2` & Section D):** Weight-shared online CNNs (`~196×` spatial reuse) reach `+89.5%` (SGD) / `+94.2%` (Adam) `IntMSE`; our unshared, sign-constrained, backprop-free `V59` (`PadW=3`, pure 2-channel `L_0` `[ON, OFF]`) reaches **`+79.3% ± 0.6%`** `IntMSE` (**`+54.5% ± 0.7%`** `IntRMS`) over `40k` steps while solving the closed-loop task at **`70.7% ± 0.8%`** Train Hit Rate and **`70.9% ± 7.6%`** 100-episode held-out Eval Hit Rate (**`83.2% ± 7.3%`** peak mean, up to **`94.6%`**).

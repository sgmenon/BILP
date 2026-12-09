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

| ID                  | Variant                                    |     Eval MSE      |  MSE Impr %   |   Pos Acc %   | `Δ vs Base` (MSE / Pos) | Active Edge % |  Time (s)  |
| :------------------ | :----------------------------------------- | :---------------: | :-----------: | :-----------: | :---------------------: | :-----------: | :--------: |
| `A1_full_3fp`       | Full BILP (cosine Kp, Ki>0, syn+AIS)       | 0.01095 ± 0.00151 | +80.3% ± 2.7% | 91.7% ± 2.6%  |      Baseline (ON)      |  7.4% ± 0.2%  | 20.4 ± 0.6 |
| `A2_frozen_hidden`  | Frozen hidden layers (output-only)         | 0.02276 ± 0.00023 | +59.0% ± 0.4% | 27.1% ± 5.2%  |  -21.3 pts / -64.6 pts  |  7.3% ± 0.2%  | 16.2 ± 0.8 |
| `A3a_no_kp_b`       | No bias plasticity (Kp_b=0, Ki=0)          | 0.01202 ± 0.00134 | +78.4% ± 2.4% | 90.6% ± 4.2%  |   -1.9 pts / -1.0 pts   |  7.4% ± 0.1%  | 20.2 ± 1.7 |
| `A3b_fixed_kp`      | Fixed Kp (no persistence adaptation)       | 0.01115 ± 0.00088 | +79.9% ± 1.6% | 93.5% ± 4.0%  |   -0.4 pts / +1.8 pts   |  7.2% ± 0.2%  | 19.6 ± 1.2 |
| `A3d_dopamine_kp`   | Outcome-driven dopamine Kp                 | 0.01262 ± 0.00284 | +77.3% ± 5.1% | 91.7% ± 4.4%  |   -3.0 pts / +0.0 pts   |  7.4% ± 0.3%  | 19.1 ± 1.2 |
| `A4a_noisy_with_ki` | Noisy/offset dot (sigma=0.08, +0.05), Ki>0 | 0.02965 ± 0.00451 | +46.6% ± 8.1% | 21.6% ± 10.8% |   Noisy Base (Ki ON)    | 23.2% ± 2.6%  | 22.0 ± 1.8 |
| `A4b_noisy_no_ki`   | Noisy/offset dot (sigma=0.08, +0.05), Ki=0 | 0.02992 ± 0.00164 | +46.1% ± 3.0% | 19.7% ± 6.3%  |   -0.5 pts / -2.0 pts   | 24.1% ± 3.0%  | 22.0 ± 0.3 |
| `A5a_synaptic_only` | Synaptic bias only (AIS threshold=0)       | 0.01134 ± 0.00133 | +79.6% ± 2.4% | 91.1% ± 2.7%  |   -0.7 pts / -0.5 pts   |  7.5% ± 0.2%  | 20.8 ± 0.6 |
| `A5b_somatic_only`  | Somatic AIS bias only (b_ij=0)             | 0.00592 ± 0.00010 | +89.3% ± 0.2% | 99.9% ± 0.2%  |   +9.1 pts / +8.2 pts   | 14.7% ± 0.4%  | 22.3 ± 0.8 |
| `A6_dense_narrow`   | Dense narrower (64 units, 100% conn)       | 0.01986 ± 0.00109 | +64.3% ± 2.0% | 57.6% ± 1.3%  |  -16.0 pts / -34.1 pts  |  6.9% ± 0.7%  | 8.5 ± 0.1  |
| `A7_inactive_edges` | No eligibility gating (update all edges)   | 0.01591 ± 0.00238 | +71.4% ± 4.3% | 76.6% ± 3.4%  |  -8.9 pts / -15.1 pts   |  3.7% ± 0.1%  | 21.0 ± 0.4 |
| `A8_unlocked_gaba`  | GABA_A inhibitory bias unlocked            | 0.00873 ± 0.00375 | +84.3% ± 6.7% | 92.3% ± 9.2%  |   +4.0 pts / +0.7 pts   |  4.3% ± 0.6%  | 22.6 ± 0.9 |

---

## Section B — Deep Moving Dot (2L & 3L): Conductance, Credit Assignment & ON/OFF (`10k` steps, 3 seeds `42..44`)

| ID                         | Variant                                   |     Eval MSE      |   MSE Impr %   | `Δ MSE vs Base`  |  Pos Acc %   | Dead Hidden % |  Time (s)  |
| :------------------------- | :---------------------------------------- | :---------------: | :------------: | :--------------: | :----------: | :-----------: | :--------: |
| `B1a_2L_conductance`       | 2L Full BILP (Eq. 3.1 conductance)        | 0.01489 ± 0.00133 | +73.2% ± 2.4%  | 2L Baseline (ON) | 83.2% ± 4.4% | 65.7% ± 0.3%  | 37.2 ± 0.7 |
| `B1b_2L_additive`          | 2L Additive (current-based)               | 0.04388 ± 0.01020 | +21.0% ± 18.4% |    -52.2 pts     | 3.9% ± 3.4%  | 64.9% ± 9.4%  | 28.0 ± 0.8 |
| `B2a_3L_plasticity_replay` | 3L Full BILP (conductance + Δw credit)    | 0.03593 ± 0.00206 | +35.3% ± 3.7%  | 3L Baseline (ON) | 3.5% ± 0.7%  | 46.9% ± 0.7%  | 53.5 ± 2.5 |
| `B2b_3L_additive`          | 3L Additive (current-based)               | 0.05556 ± 0.00000 |  +0.0% ± 0.0%  |    -35.3 pts     | 0.0% ± 0.0%  | 84.1% ± 0.6%  | 36.4 ± 1.3 |
| `B2c_3L_inverse_replay`    | 3L Naive 1/w inverse replay (no Δw proxy) | 0.05556 ± 0.00000 |  +0.0% ± 0.0%  |    -35.3 pts     | 0.0% ± 0.0%  | 100.0% ± 0.0% | 42.6 ± 0.3 |
| `B2d_3L_frozen_hidden`     | 3L Frozen hidden layers                   | 0.05529 ± 0.00010 |  +0.5% ± 0.2%  |    -34.8 pts     | 0.1% ± 0.2%  | 67.9% ± 9.8%  | 22.1 ± 1.7 |
| `B3_3L_net_diff_on_off`    | 3L Legacy net-diff [e, -e] ON/OFF         | 0.03999 ± 0.00045 | +28.0% ± 0.8%  |     -7.3 pts     | 5.5% ± 3.1%  | 42.0% ± 2.2%  | 50.2 ± 1.9 |

---

## Section C — `16×16` Pong Ablations & CNN V1 Comparison (`8ch V1_2 / 2ch L_sm`, `15k` steps, 3 seeds `42..44`, 50-ep eval, `PadW=3`)

| ID                            | Variant                                                                                                                  | Playfield `IntMSE %` | Playfield `IntRMS %` |  Train Hit %  | 50-Ep Eval Hit % | `Δ vs Base` (`IntMSE` / `Hit`) | `both>0.95`  |   Time (s)   |
| :---------------------------- | :----------------------------------------------------------------------------------------------------------------------- | :------------------: | :------------------: | :-----------: | :--------------: | :----------------------------: | :----------: | :----------: |
| `C2a_online_cnn_sgd`          | Online Backprop CNN (SGD, 3-layer k=5/3/1)                                                                               |    +89.5% ± 0.5%     |    +67.7% ± 0.7%     |      --       |        --        |         +21.4 pts / --         |      --      |  5.7 ± 0.8   |
| `C2b_online_cnn_adam`         | Online Backprop CNN (Adam, 3-layer k=5/3/1)                                                                              |    +94.2% ± 0.6%     |    +76.0% ± 1.3%     |      --       |        --        |         +26.1 pts / --         |      --      |  6.6 ± 1.4   |
| `C1_full_3fp`                 | Full BILP V59 (2ch L0 [ON, OFF], Eq. 3.1 conductance + lateral GABA_A gamma=1.0, GABA locked, ON/OFF, tonic, +Kd, DA Kp) |    +68.1% ± 1.9%     |    +43.6% ± 1.7%     | 58.1% ± 3.2%  |   72.0% ± 6.4%   |         Baseline (ON)          | 2.9% ± 0.4%  | 171.6 ± 8.7  |
| `C3_additive`                 | Additive (current-based) integration                                                                                     |    +69.9% ± 1.3%     |    +45.2% ± 1.2%     | 50.9% ± 2.1%  |   63.9% ± 6.6%   |      +1.8 pts / -8.1 pts       | 10.6% ± 0.7% | 152.3 ± 7.1  |
| `C3b_additive_lmotor_softmax` | Additive integration + stellate softmax on L_motor                                                                       |    +70.1% ± 1.8%     |    +45.3% ± 1.6%     | 52.5% ± 0.9%  |   56.1% ± 4.5%   |      +2.0 pts / -15.9 pts      | 0.0% ± 0.0%  | 152.4 ± 6.9  |
| `C4_unlocked_gaba`            | GABA_A inhibitory bias unlocked                                                                                          |    +71.1% ± 2.0%     |    +46.2% ± 1.8%     | 63.7% ± 1.7%  |   64.1% ± 7.8%   |      +2.9 pts / -7.8 pts       | 3.5% ± 0.8%  | 149.2 ± 7.6  |
| `C5_no_synaptic_bias`         | No synaptic bias (b_ij == 0)                                                                                             |    +45.6% ± 8.7%     |    +26.4% ± 5.8%     | 57.1% ± 37.5% |   28.0% ± 9.1%   |     -22.5 pts / -43.9 pts      | 5.7% ± 1.2%  | 215.5 ± 14.1 |
| `C6_net_diff_on_off`          | Legacy net-diff [e, -e] V1_pred                                                                                          |    +54.6% ± 7.5%     |    +32.7% ± 5.4%     | 69.7% ± 14.0% |  65.4% ± 12.0%   |      -13.6 pts / -6.5 pts      | 5.5% ± 4.3%  | 172.3 ± 9.9  |
| `C7a_stellate_softmax`        | Legacy stellate masked-softmax WTA (vs lateral GABA_A)                                                                   |    +61.3% ± 0.7%     |    +37.8% ± 0.6%     | 53.2% ± 5.6%  |   71.6% ± 7.1%   |      -6.8 pts / -0.4 pts       | 3.1% ± 0.3%  | 189.2 ± 1.3  |
| `C7b_hard_argmax_wta`         | Legacy hard argmax WTA (vs lateral GABA_A)                                                                               |    +50.8% ± 0.4%     |    +29.9% ± 0.3%     | 64.2% ± 5.7%  |  61.4% ± 10.0%   |     -17.3 pts / -10.6 pts      | 3.8% ± 0.7%  | 175.4 ± 4.9  |
| `C7c_no_wta`                  | No lateral WTA                                                                                                           |    +26.9% ± 4.0%     |    +14.5% ± 2.4%     | 87.1% ± 14.1% |  34.7% ± 10.8%   |     -41.3 pts / -37.3 pts      | 5.9% ± 0.9%  | 183.2 ± 4.5  |
| `C7d_lateral_gaba_05`         | Weak lateral GABA_A conductance WTA (gamma=0.5)                                                                          |    +44.9% ± 8.1%     |    +25.9% ± 5.6%     | 68.5% ± 18.1% |  47.5% ± 12.6%   |     -23.2 pts / -24.5 pts      | 4.7% ± 1.1%  | 175.0 ± 5.4  |
| `C8_non_tonic_lmotor`         | Non-tonic excitatory L_motor (u_rest=0, s=+1)                                                                            |    +73.1% ± 0.9%     |    +48.1% ± 0.9%     | 27.1% ± 1.4%  |   24.2% ± 1.9%   |      +5.0 pts / -47.7 pts      | 0.0% ± 0.0%  | 163.8 ± 6.1  |
| `C9_no_kd`                    | No derivative damping (K_D=0)                                                                                            |    +70.8% ± 0.4%     |    +45.9% ± 0.3%     | 51.4% ± 1.8%  |   72.2% ± 7.0%   |      +2.6 pts / +0.2 pts       | 3.2% ± 0.7%  | 166.2 ± 4.4  |
| `C10a_cosine_kp`              | Cosine persistence Kp (no dopamine)                                                                                      |    +66.0% ± 0.7%     |    +41.7% ± 0.6%     | 57.9% ± 2.4%  |   71.7% ± 6.8%   |      -2.2 pts / -0.3 pts       | 3.0% ± 0.3%  | 159.4 ± 17.7 |
| `C10b_fixed_kp`               | Fixed Kp (no dopamine, no cosine)                                                                                        |    +68.0% ± 2.9%     |    +43.5% ± 2.5%     | 58.2% ± 2.0%  |   72.4% ± 3.3%   |      -0.1 pts / +0.4 pts       | 3.3% ± 0.3%  | 141.1 ± 12.4 |
| `C11_no_ki`                   | No integral bias term (K_I=0)                                                                                            |    +66.8% ± 3.3%     |    +42.5% ± 2.9%     | 56.5% ± 1.4%  |   75.2% ± 3.5%   |      -1.3 pts / +3.2 pts       | 2.9% ± 0.3%  | 141.8 ± 11.0 |

> [!NOTE]
> **Interpreting positive `IntMSE` deltas in motor-impaired/undamped cells (`C3`, `C3b`, `C4`, `C8`, `C9`) against the `V59` `C1_full_3fp` baseline (`+68.1% IntMSE` / `72.0% Eval Hit`):**
>
> - **`C3_additive` (`+1.8 pts IntMSE`, `-8.1 pts Hit`), `C3b_additive_lmotor_softmax` (`+2.0 pts IntMSE`, `-15.9 pts Hit`), `C4_unlocked_gaba` (`+2.9 pts IntMSE`, `-7.8 pts Hit`), & `C8_non_tonic_lmotor` (`+5.0 pts IntMSE`, `-47.7 pts Hit`):** Removing conductance shunting (`C3`/`C3b`), unlocking `GABA_A` biases (`C4`), or removing tonic `L_motor` baseline (`C8`) degrades or crashes closed-loop motor control (`63.9%` / `56.1%` / `64.1%` / `24.2%` vs `72.0%`, with `C3` co-saturating both motor outputs `10.6%` of steps), which eliminates paddle-induced ball bounces and leaves `V1` predicting simpler near-linear trajectories at `15k`. As Section B shows (`B1`, `B2`), conductance shunting is also mandatory for deep multi-layer credit assignment (`-52.2 pts` / `-35.3 pts`).
> - **`C9_no_kd` (`+2.6 pts IntMSE`, `-6.7 pts Train Hit`, `+0.2 pts Eval Hit`):** At the short `15k` horizon, disabling derivative damping (`K_D=0`) lowers online training hit rate (`51.4% ± 1.8%` vs `58.1% ± 3.2%`) while matching held-out Eval Hit (`72.2%` vs `72.0%`) and nudging `IntMSE` `+2.6 pts` (`+70.8%` vs `+68.1%`); long-horizon `40k` `K_D` comparisons are logged in [`EXPERIMENT_PONG_V1_CEREBELLAR.md`](EXPERIMENT_PONG_V1_CEREBELLAR.md).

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
2. **Plasticity-Replay Unlocks Multi-Layer Credit Assignment (`B2a` vs `B2c`, `B2d`):** In 3-layer Moving Dot, using local synaptic plasticity requests (`Δw` proxy) maintains `53.1%` hidden activity and `+35.3%` MSE improvement, whereas naive `1/w` inverse replay kills **100.0%** of hidden neurons (`+0.0%` MSE) and frozen hidden layers stall at `+0.5%`.
3. **Excitatory Synaptic Bias Is Essential Under Closed-Loop Pong (`A5b` vs `C5`):** On simple `6×6` Moving Dot, removing `b_ij` increases active edges and helps (`+9.1 pts`); on `16×16` Pong (`V59`), removing `b_ij` collapses Eval Hit Rate by **-43.9 pts** (`72.0% -> 28.0%`), cuts `IntMSE` by **-22.5 pts** (`+68.1% -> +45.6%`), nearly doubles motor co-saturation (`2.9% -> 5.7%`), and slows compute **1.26×** (`171.6s -> 215.5s`).
4. **Conductance Integration, Locked `GABA_A`, & Tonic `L_motor` Protect Deep Stacks and Disinhibitory Control (`B1`, `B2`, `C3`, `C4`, `C8`):** Additive integration collapses 2L/3L Moving Dot (`-52.2 pts` / `-35.3 pts`) and degrades Pong Eval Hit by **-8.1 pts** (`72.0% -> 63.9%`, spiking `both>0.95` **3.7×** to `10.6%`; **-15.9 pts** to `56.1%` even with softmax on `L_motor` in `C3b`). Unlocking `GABA_A` biases (`C4`) drops Eval Hit **-7.8 pts** (`64.1% ± 7.8%`), and removing tonic pacemaker rest (`C8`) collapses Pong to random (**-47.7 pts**, `24.2%`).
5. **Pure Eq. 3.1 Lateral `GABA_A` Conductance Beats Masked-Softmax, Hard `argmax`, and Weak `γ=0.5` WTA (`C7a–d`):** Removing lateral inhibition (`C7c`) drops `-41.3 pts` `IntMSE` / `-37.3 pts` Hit (`34.7%`), halving `γ=0.5` (`C7d`) drops `-23.2 pts` `IntMSE` / `-24.5 pts` Hit (`47.5%`), hard `argmax` (`C7b`) drops `-17.3 pts` `IntMSE` / `-10.6 pts` Hit (`61.4%`), and legacy masked-softmax (`C7a`) drops `-6.8 pts` `IntMSE` (`+61.3%`) / `-0.4 pts` Hit (`71.6%`, `189.2s`), whereas unified Eq. 3.1 `V59` (`C1`, `γ=1.0`, zero `softmax`) achieves **`+68.1% ± 1.9%`** `IntMSE` and **`72.0% ± 6.4%`** Eval Hit (`171.6 ± 8.7s`).
6. **Rectified ON/OFF, Adaptive `K_P`, & Integral `K_I` Contributions (`B3`, `C6`, `C10`, `C11`):** Replacing per-channel rectified ON/OFF targets with net difference `[e, -e]` drops `-7.3 pts` MSE on 3L Moving Dot (`B3`) and **`-13.6 pts` `IntMSE` / `-6.5 pts` Hit** on Pong (`C6`: `+54.6% / 65.4%`). Switching to cosine `K_P` (`C10a`: `-2.2 pts` `IntMSE` / `-0.3 pts` Hit) or zeroing `K_I` (`C11`: `-1.3 pts` `IntMSE` / `-1.6 pts` Train Hit, `+3.2 pts` Eval Hit) trims `15k` visual prediction accuracy while `C10b_fixed_kp` remains within `-0.1 pts` `IntMSE` / `+0.4 pts` Hit at `15k`.
7. **Unshared BILP `V59` vs. Weight-Shared Backprop CNN (`C2` & Section D):** Weight-shared online CNNs (`~196×` spatial reuse) reach `+89.5%` (SGD) / `+94.2%` (Adam) `IntMSE`; our unshared, sign-constrained, backprop-free `V59` (`PadW=3`, pure 2-channel `L_0` `[ON, OFF]`) reaches **`+79.3% ± 0.6%`** `IntMSE` (**`+54.5% ± 0.7%`** `IntRMS`) over `40k` steps while solving the closed-loop task at **`70.7% ± 0.8%`** Train Hit Rate and **`70.9% ± 7.6%`** 100-episode held-out Eval Hit Rate (**`83.2% ± 7.3%`** peak mean, up to **`94.6%`**).

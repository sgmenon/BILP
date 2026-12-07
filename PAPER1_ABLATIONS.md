# Paper 1 Controlled Ablation Suite & Multi-Seed Benchmark

Comprehensive multi-seed ablation study for Paper 1 (_Three-Factor Plasticity with Conductance Integration and Local Predictive Credit Assignment_), targeting _Biological Cybernetics_.

All ablation hooks are strictly isolated inside [`experiments/paper1_ablations.py`](experiments/paper1_ablations.py) so core network implementations (`experiments/moving_dot/deep.py`, `experiments/pong/network.py`, `experiments/common/`) remain free of conditional switches.

## Reproducible Commands

```bash
# Section A: Moving Dot 1L ablations (3 seeds x 10k steps)
python -m experiments.paper1_ablations --section moving_dot --seeds 3 --md-obs 10000

# Section B: Deep Moving Dot 2L & 3L ablations (3 seeds x 10k steps)
python -m experiments.paper1_ablations --section deep --seeds 3 --md-obs 10000

# Section C: 16x16 Pong ablations + Online CNN V1 baseline (3 seeds x 15k steps)
python -m experiments.paper1_ablations --section pong --seeds 3 --pong-obs 15000

# Section D: Final V56 40k multi-seed benchmark (5 seeds x 40k steps, 100-ep eval)
python -m experiments.paper1_ablations --section final_pong --seeds 5 --final-obs 40000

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
| `A1_full_3fp`       | Full 3FP (cosine Kp, Ki>0, syn+AIS)        | 0.01095 ± 0.00151 | +80.3% ± 2.7% | 91.7% ± 2.6%  |      Baseline (ON)      |  7.4% ± 0.2%  | 20.4 ± 0.6 |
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
| `B1a_2L_conductance`       | 2L Full 3FP (Eq. 3.1 conductance)         | 0.01489 ± 0.00133 | +73.2% ± 2.4%  | 2L Baseline (ON) | 83.2% ± 4.4% | 65.7% ± 0.3%  | 37.2 ± 0.7 |
| `B1b_2L_additive`          | 2L Additive (current-based)               | 0.04388 ± 0.01020 | +21.0% ± 18.4% |    -52.2 pts     | 3.9% ± 3.4%  | 64.9% ± 9.4%  | 28.0 ± 0.8 |
| `B2a_3L_plasticity_replay` | 3L Full 3FP (conductance + Δw credit)     | 0.03593 ± 0.00206 | +35.3% ± 3.7%  | 3L Baseline (ON) | 3.5% ± 0.7%  | 46.9% ± 0.7%  | 53.5 ± 2.5 |
| `B2b_3L_additive`          | 3L Additive (current-based)               | 0.05556 ± 0.00000 |  +0.0% ± 0.0%  |    -35.3 pts     | 0.0% ± 0.0%  | 84.1% ± 0.6%  | 36.4 ± 1.3 |
| `B2c_3L_inverse_replay`    | 3L Naive 1/w inverse replay (no Δw proxy) | 0.05556 ± 0.00000 |  +0.0% ± 0.0%  |    -35.3 pts     | 0.0% ± 0.0%  | 100.0% ± 0.0% | 42.6 ± 0.3 |
| `B2d_3L_frozen_hidden`     | 3L Frozen hidden layers                   | 0.05529 ± 0.00010 |  +0.5% ± 0.2%  |    -34.8 pts     | 0.1% ± 0.2%  | 67.9% ± 9.8%  | 22.1 ± 1.7 |
| `B3_3L_net_diff_on_off`    | 3L Legacy net-diff [e, -e] ON/OFF         | 0.03999 ± 0.00045 | +28.0% ± 0.8%  |     -7.3 pts     | 5.5% ± 3.1%  | 42.0% ± 2.2%  | 50.2 ± 1.9 |

---

## Section C — `16×16` Pong Ablations & CNN V1 Comparison (`8ch V1_2 / 2ch L_sm`, `15k` steps, 3 seeds `42..44`, 50-ep eval)

| ID                            | Variant                                                                        | Playfield `IntMSE %` | Playfield `IntRMS %` | Train Hit %  | 50-Ep Eval Hit % | `Δ vs Base` (`IntMSE` / `Hit`) | `both>0.95` |   Time (s)   |
| :---------------------------- | :----------------------------------------------------------------------------- | :------------------: | :------------------: | :----------: | :--------------: | :----------------------------: | :---------: | :----------: |
| `C2a_online_cnn_sgd`          | Online Backprop CNN (SGD, 3-layer k=5/3/1)                                     |    +86.7% ± 1.2%     |    +63.5% ± 1.6%     |      --      |        --        |         +38.8 pts / --         |     --      |  4.5 ± 0.5   |
| `C2b_online_cnn_adam`         | Online Backprop CNN (Adam, 3-layer k=5/3/1)                                    |    +92.1% ± 0.2%     |    +71.9% ± 0.3%     |      --      |        --        |         +44.2 pts / --         |     --      |  4.9 ± 0.1   |
| `C1_full_3fp`                 | Full 3FP Direct (conductance, GABA locked, ON/OFF, softmax, tonic, +Kd, DA Kp) |    +47.9% ± 1.0%     |    +27.8% ± 0.7%     | 28.9% ± 5.3% |  51.6% ± 11.2%   |         Baseline (ON)          | 3.6% ± 0.7% | 156.2 ± 0.2  |
| `C3_additive`                 | Additive (current-based) integration                                           |    +57.5% ± 1.6%     |    +34.8% ± 1.2%     | 23.3% ± 1.3% |   24.7% ± 4.9%   |      +9.6 pts / -27.0 pts      | 7.7% ± 2.3% | 132.3 ± 3.9  |
| `C3b_additive_lmotor_softmax` | Additive integration + stellate softmax on L_motor                             |    +57.7% ± 1.6%     |    +34.9% ± 1.2%     | 24.6% ± 0.3% |   25.1% ± 2.0%   |      +9.8 pts / -26.6 pts      | 0.0% ± 0.0% | 120.1 ± 0.4  |
| `C4_unlocked_gaba`            | GABA_A inhibitory bias unlocked                                                |    +57.4% ± 2.0%     |    +34.8% ± 1.5%     | 39.2% ± 6.0% |   53.8% ± 8.3%   |      +9.5 pts / +2.2 pts       | 3.4% ± 0.6% | 123.2 ± 0.9  |
| `C5_no_synaptic_bias`         | No synaptic bias (b_ij == 0)                                                   |    +42.1% ± 1.7%     |    +23.9% ± 1.2%     | 15.4% ± 1.5% |   13.6% ± 2.9%   |      -5.8 pts / -38.0 pts      | 7.0% ± 0.3% | 313.4 ± 11.1 |
| `C6_net_diff_on_off`          | Legacy net-diff [e, -e] V1_pred                                                |    +34.2% ± 2.3%     |    +18.9% ± 1.4%     | 26.7% ± 4.0% |   42.1% ± 8.0%   |      -13.8 pts / -9.6 pts      | 4.3% ± 0.7% | 157.7 ± 9.9  |
| `C7a_hard_argmax_wta`         | Legacy hard argmax WTA (vs stellate softmax)                                   |    +38.1% ± 4.8%     |    +21.4% ± 3.0%     | 39.4% ± 3.5% |  43.0% ± 13.6%   |      -9.8 pts / -8.6 pts       | 4.2% ± 1.1% | 136.0 ± 2.2  |
| `C7b_no_wta`                  | No lateral WTA                                                                 |    +31.1% ± 2.1%     |    +17.0% ± 1.3%     | 27.3% ± 1.8% |   32.1% ± 7.7%   |     -16.8 pts / -19.6 pts      | 5.1% ± 0.6% | 138.5 ± 3.4  |
| `C7c_lateral_gaba_05`         | Lateral GABA_A conductance WTA (gamma=0.5, no softmax)                         |    +45.9% ± 2.5%     |    +26.5% ± 1.7%     | 23.5% ± 2.2% |   22.8% ± 7.4%   |      -2.0 pts / -28.8 pts      | 5.9% ± 0.7% | 153.9 ± 6.1  |
| `C7d_lateral_gaba_10`         | Lateral GABA_A conductance WTA (gamma=1.0, no softmax)                         |    +54.2% ± 2.7%     |    +32.4% ± 2.0%     | 39.8% ± 4.3% |   64.4% ± 6.8%   |      +6.3 pts / +12.7 pts      | 2.9% ± 0.4% | 144.1 ± 4.0  |
| `C8_non_tonic_lmotor`         | Non-tonic excitatory L_motor (u_rest=0, s=+1)                                  |    +57.6% ± 1.4%     |    +34.9% ± 1.1%     | 15.0% ± 1.4% |   13.9% ± 3.2%   |      +9.7 pts / -37.7 pts      | 0.0% ± 0.0% | 140.1 ± 2.8  |
| `C9_no_kd`                    | No derivative damping (K_D=0)                                                  |    +49.1% ± 0.9%     |    +28.7% ± 0.6%     | 31.6% ± 0.2% |  49.6% ± 10.3%   |      +1.2 pts / -2.1 pts       | 3.7% ± 0.6% | 141.0 ± 0.6  |
| `C10a_cosine_kp`              | Cosine persistence Kp (no dopamine)                                            |    +44.1% ± 3.0%     |    +25.2% ± 2.0%     | 38.0% ± 3.4% |   52.6% ± 8.0%   |      -3.9 pts / +0.9 pts       | 3.5% ± 0.6% | 155.9 ± 3.7  |
| `C10b_fixed_kp`               | Fixed Kp (no dopamine, no cosine)                                              |    +47.1% ± 2.0%     |    +27.3% ± 1.4%     | 36.6% ± 3.4% |   48.8% ± 9.7%   |      -0.8 pts / -2.8 pts       | 3.8% ± 0.7% | 131.9 ± 4.2  |
| `C11_no_ki`                   | No integral bias term (K_I=0)                                                  |    +44.0% ± 3.6%     |    +25.2% ± 2.4%     | 32.7% ± 3.5% |   47.6% ± 3.1%   |      -3.9 pts / -4.0 pts       | 3.8% ± 0.2% | 162.2 ± 6.5  |

> [!NOTE]
> **Why `C3_additive` and `C4_unlocked_gaba` improve 15k visual `IntMSE` yet hurt or threaten motor control:**
>
> - On WTA-bounded shallow visual layers (`V1_3 -> V1_pred`), Eq. 3.1 conductance divides updates by `g_L + sum(g_kj)`, slowing early weight growth; removing that shunting denominator (`C3_additive`) or letting positive `GABA_A` biases silence inhibitory edges (`C4_unlocked_gaba`) speeds up 15k `IntMSE` (`+57.5%` / `+57.4%` vs `+47.9%`), suggesting lateral softmax WTA already bounds visual drive.
> - Conversely, conductance shunting is **essential for deep un-WTA'd credit assignment** (Section B: additive collapses 2L `+73.2% -> +21.0%` and 3L `+35.3% -> +0.0%`) and **for the inhibitory-to-tonic motor head (`L_sm -> L_motor`)**, where additive integration drops Eval Hit Rate by **-27.0 pts** (`51.6% -> 24.7%`) and doubles `both>0.95` motor saturation (`3.6% -> 7.7%`). Adding stellate softmax to `L_motor` under additive integration (`C3b_additive_lmotor_softmax`) eliminates `both>0.95` (`0.0%`) but still leaves Eval Hit collapsed at **`25.1% ± 2.0%`** (**-26.6 pts**), showing that Eq. 3.1 conductance's reversal asymptote and self-limiting sensitivity `(E_I - u_j)/(g_L + sum g)` are specifically needed for tonic disinhibition learning. Similarly, locking `GABA_A` (`b_ij == 0`) prevents slow inhibitory bias creep (`l_motor.bias = 0.0000` vs `C4` seed 44 creeping to `0.0254` and dropping to `44.2%`).
> - For `+K_D = 0.25` (`C1_full_3fp` vs `C9_no_kd`), long-horizon 40k V54/V55/V56 Pong comparisons are also logged in [`EXPERIMENT_PONG_V1_CEREBELLAR.md`](EXPERIMENT_PONG_V1_CEREBELLAR.md).

---

## Section D — Final Long-Running Pong (`40,000` steps × 5 seeds, `16ch V1_2 / 2ch L_sm`, 100-ep top-spawn eval)

### `D1`: `V56` Masked-Softmax Baseline (`seeds = 42..46`, top-spawn `y in {2,3}`, `PadW=2`, `WallDamp=1`)

|      Seed      | Train Hit % (`Hits/Misses`) | Peak Eval Hit %  | 100-Ep Eval Hit % |    `IntMSE %`     |    `IntRMS %`     | `AbsIntErr` | `both>0.95` |   Time (s)   |
| :------------: | :-------------------------: | :--------------: | :---------------: | :---------------: | :---------------: | :---------: | :---------: | :----------: |
|      `42`      |      48.2% (941/1013)       |      74.4%       |     **66.0%**     |      +66.1%       |      +41.8%       |    2.43     |    2.6%     |    630.3     |
|      `43`      |      57.9% (1051/765)       |      72.5%       |     **56.1%**     |      +62.9%       |      +39.1%       |    2.48     |    3.3%     |    607.3     |
|      `44`      |      55.4% (1024/826)       |      75.0%       |     **71.5%**     |      +64.6%       |      +40.5%       |    2.38     |    2.4%     |    630.4     |
|      `45`      |      59.4% (1067/730)       |      66.7%       |     **60.3%**     |      +55.6%       |      +33.4%       |    2.57     |    3.1%     |    633.0     |
|      `46`      |      63.6% (1109/634)       |      71.3%       |     **71.3%**     |      +66.5%       |      +42.1%       |    2.25     |    2.5%     |    587.9     |
| **Mean ± Std** |      **56.9% ± 5.7%**       | **72.0% ± 3.3%** | **65.0% ± 6.8%**  | **+63.2% ± 4.4%** | **+39.4% ± 3.6%** | 2.42 ± 0.12 | 2.8% ± 0.4% | 617.8 ± 19.7 |

### `D2`: `V58` Unified Eq. 3.1 Lateral `GABA_A` Conductance (`gamma=1.0`, zero `softmax`, `seeds = 42..46`)

|      Seed      | Train Hit % (`Hits/Misses`) | Peak Eval Hit %  | 100-Ep Eval Hit % |    `IntMSE %`     |    `IntRMS %`     | `AbsIntErr` | `both>0.95` |   Time (s)   |
| :------------: | :-------------------------: | :--------------: | :---------------: | :---------------: | :---------------: | :---------: | :---------: | :----------: |
|      `42`      |      66.5% (1137/574)       |      74.7%       |     **60.1%**     |      +64.5%       |      +40.4%       |    2.60     |    3.2%     |    767.6     |
|      `43`      |      64.1% (1129/633)       |      71.2%       |     **67.1%**     |      +61.9%       |      +38.3%       |    2.35     |    2.7%     |    725.7     |
|      `44`      |      61.3% (1100/695)       |      70.6%       |     **58.4%**     |      +68.7%       |      +44.1%       |    2.46     |    3.7%     |    740.3     |
|      `45`      |      58.6% (1059/748)       |      61.6%       |     **61.0%**     |      +69.9%       |      +45.1%       |    2.74     |    3.2%     |    746.3     |
|      `46`      |      58.2% (1055/758)       |      77.8%       |     **60.3%**     |      +72.4%       |      +47.4%       |    2.43     |    3.1%     |    731.4     |
| **Mean ± Std** |      **61.7% ± 3.5%**       | **71.2% ± 6.1%** | **61.4% ± 3.3%**  | **+67.5% ± 4.2%** | **+43.1% ± 3.7%** | 2.52 ± 0.15 | 3.2% ± 0.3% | 742.3 ± 16.3 |

### Reproduction CLI for Final 40k Model (`V58`, Unified Lateral `GABA_A`)

```bash
python -m experiments.pong.train_pong \
  --observations 40000 --eval-interval 2000 --eval-episodes 24 \
  --v1-2-channels 16 --sm-channels 2 --seed 42 \
  --save-weights artifacts/paper1_ablations/v58_40k_seed42.pt
```

---

## Key Paper 1 Takeaways

1. **Sparse, Wide & Eligible Beats Dense & Unfiltered (`A2`, `A6`, `A7`):** Freezing hidden layers cuts Moving Dot `Pos Acc` by **-64.6 pts** (`91.7% -> 27.1%`). Matching total synapses in a dense narrow layer (`64 @ 100%` vs `256 @ 25%`) drops **-34.1 pts** (`57.6%`), and updating inactive edges without `q_ij > 0` gating drops **-15.1 pts** (`76.6%`) while halving active-edge sparsity (`7.4% -> 3.7%`).
2. **Plasticity-Replay Unlocks Multi-Layer Credit Assignment (`B2a` vs `B2c`, `B2d`):** In 3-layer Moving Dot, using local synaptic plasticity requests (`Δw` proxy) maintains `53.1%` hidden activity and `+35.3%` MSE improvement, whereas naive `1/w` inverse replay kills **100.0%** of hidden neurons (`+0.0%` MSE) and frozen hidden layers stall at `+0.5%`.
3. **Excitatory Synaptic Bias Is Essential Under Closed-Loop Pong (`A5b` vs `C5`):** On simple `6×6` Moving Dot, removing `b_ij` increases active edges and helps (`+9.1 pts`); on `16×16` Pong, removing `b_ij` collapses Eval Hit Rate by **-38.0 pts** (`51.6% -> 13.6%`), doubles motor saturation (`7.0%`), and slows compute **2.0×** (`156.2s -> 313.4s`).
4. **Conductance Integration & Locked `GABA_A` Protect Deep Stacks and Tonic Motor Control (`B1`, `B2`, `C3`, `C4`, `C8`):** Additive integration collapses 2L/3L Moving Dot (`-52.2 pts` / `-35.3 pts`) and crashes Pong motor control by **-27.0 pts** (`51.6% -> 24.7%`, doubling `both>0.95` to `7.7%`). Removing tonic pacemaker rest (`u_rest = 1.0`, `GABA_A` disinhibition) on `L_motor` collapses Pong to random (**-37.7 pts**, `13.9%`).
5. **Pure Eq. 3.1 Lateral `GABA_A` Conductance Beats Masked-Softmax and Hard `argmax` WTA (`C7a–d`):** Across the 4 lateral-inhibition regimes on 15k Pong, removing inhibition hits `32.1%` Eval Hit (`+31.1%` `IntMSE`), legacy hard `argmax` reaches `43.0%` (`+38.1%` `IntMSE`), masked-softmax reaches `51.6%` (`+47.9%` `IntMSE`), and pure Eq. 3.1 hyperpolarizing lateral `GABA_A` conductance (`gamma=1.0`, zero `softmax`) surges to **`64.4% ± 6.8%`** Eval Hit (`+12.8 pts` over softmax) and **`+54.2% ± 2.7%`** `IntMSE` (`+6.3 pts`) with lower saturation (`2.9%`) and one unified equation across every layer.
6. **Rectified ON/OFF & Integral `K_I` Matter (`B3`, `C6`, `C11`):** Replacing per-channel rectified ON/OFF targets with net difference `[e, -e]` drops `-7.3 pts` MSE on 3L Moving Dot and `-13.8 pts` `IntMSE` / `-9.6 pts` Eval Hit on Pong. Zeroing `K_I` on Pong drops `-3.9 pts` `IntMSE` and `-4.0 pts` Eval Hit.
7. **Unshared 3FP V1 vs. Weight-Shared Backprop CNN (`C2` & Section D):** A 2,369-parameter weight-shared CNN (`~196×` spatial reuse) hits `+92.1%` `IntMSE` in `4.9s`; our unshared, sign-constrained, backprop-free V1 reaches **`+67.5% ± 4.2%`** `IntMSE` (`+43.1% ± 3.7%` `IntRMS`, up to **`+72.4%`**) under unified Eq. 3.1 lateral `GABA_A` (`V58` 40k) while driving **`61.7% ± 3.5%`** online Train Hit Rate (up to **`66.5%`**), **`61.4% ± 3.3%`** 100-episode held-out Eval Hit Rate (**`77.8%`** peak eval), vs. softmax `V56`'s `65.0% ± 6.8%` eval / `56.9% ± 5.7%` train.

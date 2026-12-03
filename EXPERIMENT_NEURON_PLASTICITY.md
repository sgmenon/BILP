# Experiment Log: Neuron & Plasticity Model Ablations (`moving_dot`)

Tracks core neuron & local plasticity experiments on [`experiments/moving_dot/cerebellar_network.py`](experiments/moving_dot/cerebellar_network.py), [`experiments/moving_dot/deep.py`](experiments/moving_dot/deep.py), and [`experiments/common/adaptive_correction.py`](experiments/common/adaptive_correction.py) before porting verified improvements to Pong and [`README.md`](README.md).

---

## How to Run

```bash
# Multi-layer moving dot (1, 2, or 3 hidden layers; default Eq. 3.1 conductance E=2.0, g_L=1.0)
python -m experiments.moving_dot.deep --hidden-layers 1 --observations 10000 --seed 0
python -m experiments.moving_dot.deep --hidden-layers 2 --observations 10000 --seed 0
python -m experiments.moving_dot.deep --hidden-layers 3 --observations 10000 --seed 0

# Cerebellar moving-dot sweep (1-dot 5x5 and 2-dot 6x6)
python -m experiments.moving_dot.cerebellar_sweep --observations 10000 --eval-interval 2000
python -m experiments.moving_dot.cerebellar_sweep --grid-size 6 --dots 2 --observations 10000 --eval-interval 2000

# Render GIF from saved cerebellar weights
python -m experiments.moving_dot.cerebellar_visualization --weights artifacts/cerebellar_model.pt --dots 1

# Run neuron, conductance, deep moving-dot, and cerebellar tests
pytest tests/test_conductance_and_gaba.py tests/test_deep_moving_dot.py tests/test_cerebellar_network.py -v
```

---

## Baseline (`N0`)

- **1-dot (`5×5`, 10k steps, `seed=42`):** `python -m experiments.moving_dot.cerebellar_sweep --observations=10000 --eval-interval=2000`
- **2-dot (`6×6`, 10k steps, `seed=42`):** `python -m experiments.moving_dot.cerebellar_sweep --grid-size=6 --dots=2 --observations=10000 --eval-interval=2000`

---

## Variations Log

| ID             | Hypothesis & Change                                                                                                                               | Benchmark         |                    `RMS Gain %` |                    `MSE Gain %` |            `Pos Acc %` |         `Lp / Lg Act %` | Runtime | Decision & Notes                                                                                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- | ------------------------------: | ------------------------------: | ---------------------: | ----------------------: | ------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **N0 (1-dot)** | Current baseline (`apply_soft_weight_update_` additive LTP / multiplicative LTD, PI bias, persistence `Kp`, BCM EMA)                              | `5×5`, 1-dot, 10k |                     **+79.43%** |                     **+95.77%** |              **98.3%** |            12.6% / 7.9% |   28.5s | **Baseline**                                                                                                                                                           |
| **N0 (2-dot)** | Current baseline                                                                                                                                  | `6×6`, 2-dot, 10k |                     **+27.45%** |                     **+47.36%** |              **10.8%** |            10.7% / 9.0% |   28.8s | **Baseline**                                                                                                                                                           |
| **N1 (1-dot)** | Stateless sigmoid budget scaling positive updates (`budget = 1.5× / 2.0× / 3.0× W_0`, `k = 4.0`) vs `None` (`+75.17%` / `99.2%` same-seed)        | `5×5`, 1-dot, 10k |     +59.99% / +64.27% / +68.36% |     +83.99% / +87.24% / +89.99% |  89.2% / 93.3% / 95.8% | 12.5%–12.9% / 8.9%–9.2% |     35s | **Needs tuning** — `sigmoid(4*(W_b - W)/W_b)` starts at `0.79` even at `W_0`, damping potentiation LR from step 0 and slowing 1-dot convergence                        |
| **N1 (2-dot)** | Same stateless sigmoid budget sweep (`1.5× / 2.0× / 3.0×`) vs `None` (`+26.72%` / `4.2%` same-seed)                                               | `6×6`, 2-dot, 10k | **+27.24% / +27.43% / +27.35%** | **+47.06% / +47.34% / +47.23%** | **4.2% / 5.8% / 5.8%** |      11.8%–12.0% / 8.9% |     33s | **Promising on 2-dot** — beat `None` on every budget setting (`+0.71%` RMS, `PosAcc 4.2% → 5.8%`)                                                                      |
| **N2 (1-dot)** | **Symmetric soft-ceiling potentiation** `w_max - (w_max - w) * exp(-u / (w_max - w))` mirroring multiplicative depression (zero new params/state) | `5×5`, 1-dot, 10k |                     **+79.38%** |                     **+95.75%** |              **98.3%** |            12.6% / 7.9% |   28.2s | **Adopted** — matches `N0` (`+79.43%` / `98.3%`) at full speed (zero `N1` slowdown) while removing additive/multiplicative asymmetry                                   |
| **N2 (2-dot)** | Same symmetric soft-ceiling potentiation (`N2`)                                                                                                   | `6×6`, 2-dot, 10k |                     **+27.46%** |                     **+47.38%** |              **11.7%** |            10.8% / 9.0% |   30.8s | **Adopted** — slightly beats `N0` (`+27.45%` / `10.8%`) with zero extra complexity                                                                                     |
| **N3 (1-dot)** | `Ki = 0.0` vs `Ki = 1.5e-4` ablation (with `N2` soft-ceiling + BCM homeostasis active)                                                            | `5×5`, 1-dot, 10k | **+75.56%** (`Ki=0`) vs +75.18% |          **+94.03%** vs +93.84% |     **99.2%** vs 99.2% |            13.0% / 9.4% |   31.1s | **Notable** — `Ki = 0` slightly _beat_ `Ki = 1.5e-4` once BCM homeostasis is present (`+0.38%` RMS)                                                                    |
| **N3 (2-dot)** | `Ki = 0.0` vs `Ki = 1.5e-4` ablation (with `N2` soft-ceiling + BCM homeostasis active)                                                            | `6×6`, 2-dot, 10k | **+26.79%** (`Ki=0`) vs +26.69% |          **+46.40%** vs +46.26% |       **5.0%** vs 3.3% |            12.0% / 8.3% |   31.0s | **Notable** — `Ki = 0` also slightly _beat_ `Ki = 1.5e-4` on 2-dot (`+0.10%` RMS, `PosAcc 5.0%` vs `3.3%`); worth checking on `deep.py` multi-dot before dropping `Ki` |

---

## Multi-Layer Moving Dot (`experiments/moving_dot/deep.py`) — V45: GABA\_A Inhibitory Bias Lock & Eq. 3.1 Conductance Integration

Benchmark command: `/Users/LZ3286/miniconda3/envs/backout-backprop/bin/python -m experiments.moving_dot.deep --hidden-layers {2,3} --observations 10000 --seed 0 [...]` (`Persistence MSE = 0.055556`).

| ID             | Depth    | Change Summary                                                                        |    Final MSE | `1-Step Acc` | `8-Step Rollout` | Active Edges (`L0..Lout`)   | Runtime | Decision & Finding                                                                                                                  |
| -------------- | -------- | ------------------------------------------------------------------------------------- | -----------: | -----------: | ---------------: | --------------------------- | ------: | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Deep-2L-0**  | 2 layers | Current-based baseline (default flags)                                                |     0.013821 |        90.6% |            14.8% | `5.3%, 25.2%, 25.8%`        |   25.5s | Baseline (`37,021` edges kept)                                                                                                      |
| **V45a-2L**    | 2 layers | `--lock-inhibitory-bias` ($b_{ij} \equiv 0$ on $s_i < 0$)                             |     0.013361 |    **96.7%** |            14.8% | `5.3%, 36.4%, 31.6%`        |   26.4s | **Confirmed** — +6.1 pts 1-step acc & lower MSE (`0.013361`)                                                                        |
| **V45b-2L-E1** | 2 layers | `--lock-inhibitory-bias --conductance-mode --reversal-scale 1.0` (`g_L=1.0`)          |     0.032018 |         0.0% |             6.1% | `5.4%, 33.4%, 27.8%`        |   40.9s | **Diagnosed** — $u_j$ saturates asymptotically below `+1.0` target when $E_E = 1.0$                                                 |
| **V45b-2L-E2** | 2 layers | `--lock-inhibitory-bias --conductance-mode --reversal-scale 2.0` (`g_L=1.0`)          | **0.009384** |   **100.0%** |        **16.4%** | `5.4%, 24.4%, 22.2%`        |   39.8s | **Major Gain** — -32% MSE, 100% 1-step (`99.8%` by 8k), higher 8-step rollout                                                       |
| **Deep-3L-0**  | 3 layers | Current-based baseline (default flags)                                                |     0.024473 |        40.6% |             7.0% | `5.1%, 31.6%, 61.3%, 20.5%` |   30.9s | Baseline (`41,836` edges kept)                                                                                                      |
| **V45a-3L**    | 3 layers | `--lock-inhibitory-bias` ($b_{ij} \equiv 0$ on $s_i < 0$)                             |     0.023533 |    **49.0%** |             7.6% | `5.3%, 43.7%, 63.1%, 26.0%` |   32.2s | **Confirmed** — +8.4 pts 1-step acc & lower MSE                                                                                     |
| **V45b-3L-E1** | 3 layers | `--lock-inhibitory-bias --conductance-mode --reversal-scale 1.0` (`g_L=1.0`)          |     0.039817 |         0.0% |             5.5% | `5.3%, 41.2%, 60.5%, 25.8%` |   46.2s | **Diagnosed** — same asymptotic $E_E = 1.0$ ceiling as 2L                                                                           |
| **V45b-3L-E2** | 3 layers | `--lock-inhibitory-bias --conductance-mode --reversal-scale 2.0` (`g_L=1.0`)          | **0.015338** |    **95.7%** |        **16.6%** | `5.4%, 39.3%, 59.5%, 20.7%` |   47.1s | **Major Gain** — +55.1 pts 1-step acc & >2x 8-step rollout over 3L baseline                                                         |
| **V45b-1L-E2** | 1 layer  | Unified Eq. 3.1 conductance (`E=2.0, g_L=1.0`) + GABA\_A lock ($b_{ij} \equiv 0$ inh) | **0.006312** |   **100.0%** |            18.6% | `5.3%, 14.3%`               |   32.2s | **Baseline (`1L`)** — hits `100.0%` by obs 6k (`99.6%` @ 4k)                                                                        |
| **V46-1L**     | 1 layer  | `--no-synaptic-bias` ($b_{ij} \equiv 0$ on **all** synapses)                          |     0.012231 |   **100.0%** |        **19.3%** | `5.4%, 22.2%`               |   33.5s | **Evaluated (`--no-synaptic-bias`)** — matches `100%` 1-step (slower @ 8k), 2× MSE (`0.0122` vs `0.0063`), `19.3%` rollout          |
| **V46-2L**     | 2 layers | `--no-synaptic-bias` ($b_{ij} \equiv 0$ on **all** synapses)                          |     0.021471 |        60.4% |            13.7% | `5.4%, 40.3%, 46.2%`        |   38.4s | **Regressed (`-39.6` pts vs `V45b-2L-E2`)** — dense fan-in (`297.7` vs `20.2`) floods target-NLMS and loses NMDA gating             |
| **V46-3L**     | 3 layers | `--no-synaptic-bias` ($b_{ij} \equiv 0$ on **all** synapses)                          |     0.036096 |         3.9% |             5.1% | `5.4%, 53.0%, 96.1%, 66.5%` |   47.5s | **Severe Regression (`3.9%` vs `95.7%` `V45b-3L-E2`)** — `96.1%` active L2→L3 & `299.9/300` fan-in destroys deep credit selectivity |

> **Note on V46 (`--no-synaptic-bias`) ablation:** Removing excitatory dendritic thresholds $b_{ij}$ severely degraded 2L/3L deep moving dot (and Pong `V46-direct`/`V46-cer`), confirming that local dendritic thresholding preserves sparse active fan-in and credit selectivity under the current architecture. Caveat: initial weights, somatic AIS thresholds, and calibration constants were tuned for the $b_{ij} \ge 0$ regime and were not re-calibrated specifically for $b_{ij} \equiv 0$.

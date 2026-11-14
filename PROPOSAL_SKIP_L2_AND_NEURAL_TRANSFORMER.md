# Proposal: Direct Cerebellar Input (Skip $L_2$) and a Neuron-Modeled Object-Tracking Transformer

## 1. Diagnosis: Why the Current Cerebellar Stack Underperforms

In the current `CerebellarMovingDotPredictor` ([cerebellar_network.py](experiments/moving_dot/cerebellar_network.py)), an intermediate $L_2$ embedding layer sits between sensory dynamics and the cerebellar loop (`L0, L1, Lp[t-1] -> L2 -> Lg -> Lp -> Lout`), while `l2_vel_head` predicts $\widehat{L_0}[t+1]$ directly from $L_2[t]$.

Measured on the `5×5` moving-dot sweeps (`10,000` steps, `Embed=16×16`, `Granule=40×40`, `Purkinje=16×16`):

| Task                                    | Persistence MSE | `Just L2` MSE Gain | `L2 + Lout` MSE Gain | $L_{\text{out}}$ $\Delta$MSE over $L_2$ | Final Pos Acc |
| :-------------------------------------- | :-------------: | :----------------: | :------------------: | :-------------------------------------: | :-----------: |
| **1-Dot** (`cerebellar_model.pt`)       |   `0.080000`    |     `+94.31%`      |      `+95.79%`       |                `+1.47%`                 |    `98.3%`    |
| **2-Dot** (`cerebellar_model_2dots.pt`) |   `0.143333`    |     `+45.70%`      |      `+45.76%`       |                `+0.07%`                 |    `9.2%`     |

Two structural bottlenecks are visible:

1. **Low-dimensional motion is already solved locally by $L_2$, while higher-dimensional 2-dot structure is lost before $L_g$.** Following Rao & Ballard predictive coding, `l2_vel_head` ($L_2 \to L_0[t+1]$) is _supposed_ to predict its own inputs locally. On 1-dot, that low-dimensional 1st-order prediction already captures `+94.31%`, leaving little residual for $L_g \to L_p \to L_{\text{out}}$ to refine (`+1.47%`). On 2-dot, however, where higher-dimensional feature extraction and nonlinear refinement _are_ needed, `L2` compresses `[L0, L1, Lp[t-1]]` down to `256` units before `Lg` (`1600` units) ever sees the raw velocity/acceleration signals—so $L_{\text{out}}$ only adds `+0.07%`.
2. **Retinotopic sheets cannot bind object identity.** Even without $L_2$, pixel-indexed sheets mix two dots into one superimposed spatial map. When two dots occupy neighboring pixels, cross paths, or bounce asynchronously, a purely local retinotopic layer has no way to keep Dot A's `(position, velocity)` state separated from Dot B's, causing blurry multi-candidate outputs (`9.2%` PosAcc).

---

## 2. Phase 1 Experiment: Skip $L_2$ and Feed Velocity + Acceleration Directly to $L_g$

Before adding any new mechanism, test the cerebellar circuit cleanly by removing the $L_2$ shortcut.

### Proposed Wiring

- **Inputs to Granule $L_g[t]$**: Concatenate `[L0[t], L1[t], Lp[t-1]]` directly into `Lg` (`SparseConnectionLayer` with 2D Gaussian retinotopic masks `build_spatial_mask` and open-loop coincidence thresholding calibrated on $L_g$).
- **Removed paths**: Remove `L2`, `l2_vel_head`, and `lg_pred` (or keep `lg_pred` disabled by default so $L_g$ is shaped strictly by cerebellar backout and coincidence gating).
- **Readout**: `Lg[t] -> Lp[t] (basket-cell WTA + EMA homeostasis) -> Lout[t] -> predicted L0[t+1]`.

### Why This Tests the Cerebellar Premise

- Gives the `40×40` sparse granule expansion direct access to **velocity ($L_0$)**, **acceleration ($L_1$)**, and **Purkinje feedback ($L_p[t-1]$)**—effectively upgrading a direct granule–Purkinje predictor with 1st- and 2nd-order temporal dynamics.
- Forces 100% of velocity prediction through `Lg -> Lp -> Lout`, eliminating the competing `l2_vel_head` shortcut.
- **Diagnostic outcome**:
  - If skipping $L_2$ lets `Lg -> Lp -> Lout` match `~95%` (1-dot) and improve 2-dot over `+45.8%`, $L_2$ was purely an interfering bottleneck.
  - Any remaining 2-dot ceiling (especially low `PosAcc`) cleanly isolates the **object-tracking / binding deficit**.

---

## 3. Phase 2 Proposal: A Simple Neural Transformer for Object Tracking

To track multiple moving dots accurately without autograd or dense matrix multiplication oracles, we need **slot-based attention** built out of our existing neuron primitives (`SparseConnectionLayer`, `TwoInputComparatorLayer`, lateral inhibition, and PI/backout plasticity).

### Core Idea: Route Pixels Into Persistent Object Slots

A standard retinotopic layer binds computation to fixed coordinates `(y, x)`, so every time a dot steps to a new pixel its representation must re-activate different weights. A minimal Slot-Attention Transformer flips this:

- Keep **$K$ object slots** ($k = 1 \dots K$, e.g. $K = 2$ or $3$ neural sub-circuits), each maintaining one tracked object's state $S_k[t]$ (position + velocity).
- Use **neural cross-attention** over the grid pixels $m = 1 \dots G^2$ to route _only_ the pixels belonging to object $k$ into slot $k$.
- Run a **shared cerebellar predictor** (`Lg -> Lp -> Lout`) inside/per slot on that unmixed single-object signal, then scatter each slot's predicted next state back to pixel coordinates.

```
Sensory Grid (m = 1..G²)                Attention Router                  K Object Slots (k = 1..K)
  Key Km   = [pos_m, L0_m, L1_m]  ──┐
  Value Vm = [L0_m, L1_m]         ──┼─▶ Opponent Match + Slot WTA (α_km) ─▶ Gated Slot State S_k[t]
                                    │                                             │
  Slot Query Q_k = [pred pos_k,  ───┘                                             ▼
                    pred vel_k]  ◀───── (z⁻¹ feedback) ◀─── Shared Cerebellar Predictor (Lg → Lp → Lout)
                                                                                  │
                                                                                  ▼
                                                             Sum across k = 1..K ─▶ Next L0[t+1]
```

### Mapping Transformer Operations to Existing Neuron Primitives

| Transformer Component                                    | Standard DL Form                       | Proposed Neural Equivalent (No Autograd)                                                                                                                                                                                                         |
| :------------------------------------------------------- | :------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tokens ($m = 1 \dots G^2$)**                           | Patch embeddings + positional encoding | Pixel columns carrying sensory `[x_m, L0_m, L1_m]` + fixed 2D coordinate activations `pos_m` (`count_coordinates`).                                                                                                                              |
| **Slot Queries ($Q_k$)**                                 | Learned latent slot vectors            | Persistent recurrent slot prediction `[ŷ_k, x̂_k, v̂_yk, v̂_xk]` updated by slot feedback (`z⁻¹`).                                                                                                                                                  |
| **Query–Key Similarity ($Q_k \cdot K_m$)**               | Dot product + scaling                  | **`TwoInputComparatorLayer` / opponent coincidence**: low discrepancy `\|Q_k - pos_m\|` combined with active sensory motion `\|L0_m\|` produces positive affinity unit `A_km`.                                                                   |
| **Softmax Competition ($\alpha\_{km}$)**                 | $\text{softmax}_k(A_{km})$             | **Basket-cell / interneuron lateral WTA across slots $k$** for each pixel $m$: competing affinity neurons inhibit one another (`α_km = ReLU(A_km - γ Σ_{j≠k} A_jm)`), assigning active pixel $m$ to its closest-matching slot $k^*$.             |
| **Attention-Weighted Value ($\sum_m \alpha\_{km} V_m$)** | Dynamic bilinear product               | **Thresholded coincidence gating** on `SparseConnectionLayer` edges: value dendrites from pixel $m$ to slot $k$ require both sensory signal $V_m > 0$ and slot-assignment excitation $\alpha_{km} > 0$ (inhibited when competing slots win $m$). |
| **Per-Token MLP + Residual**                             | Feedforward block                      | **Shared cerebellar predictor (`Lg -> Lp -> Lout`)** operating on Slot $k$'s clean unmixed `(pos, vel, acc)` state, plus residual persistence of slot coordinates.                                                                               |
| **Credit Assignment**                                    | Backprop through attention             | **Eligibility-gated backout**: prediction error at pixel $m$ is routed back _only_ through the slot $k$ whose assignment edge $\alpha_{km}$ was active on step $t$, updating slot dynamics via `apply_soft_weight_update_` and `PICorrection`.   |

### Handling Unclaimed Dots (New Entries / Collisions)

- If an active velocity pixel $m$ has low affinity with _all_ occupied slots (high opponent discrepancy across $k = 1 \dots K$), a **novelty/mismatch threshold** routes pixel $m$ into the quietest/unoccupied slot (driven by slow EMA activity homeostasis, matching the rest of the codebase).
- If two dots overlap or collide inside one slot briefly, cross-slot lateral repulsion between slot queries ($|Q_1 - Q_2| < \epsilon$ penalty) and per-slot velocity inertia (`L1` / `Lp` feedback) help each slot keep its own momentum vector through crossing trajectories.

---

## 4. Incremental Evaluation Plan

1. **Step 1 — Skip-$L_2$ Baseline**:
   Add a `--skip-l2` mode (or direct cerebellar variant) feeding `[L0, L1, Lp[t-1]]` directly to `Lg -> Lp -> Lout`, removing `l2_vel_head`. Run 1-dot and 2-dot `5×5` (`10,000` steps) to establish what pure velocity + acceleration in `Lg` achieves.
2. **Step 2 — 2-Slot Neural Cross-Attention Prototype**:
   Implement $K=2$ slots with fixed 2D position codes (`pos_m`), opponent `Q_k vs pos_m` comparators, lateral WTA routing across slots, and gated value transfer into two shared-weight cerebellar predictors. Compare 2-dot `MSE Gain` and `Pos Acc` directly against the `+45.76%` / `9.2%` baseline.
3. **Step 3 — Learned Keys & Slot-Interaction Granule Mixing**:
   Unfreeze `Q`/`K` feature weights under backout plasticity so slots can bind to non-spatial features (e.g. velocity direction or appearance) and allow cross-slot inputs in `Lg` to model dot–dot collisions.

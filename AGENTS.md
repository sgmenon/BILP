# Workspace Rules: Architecture Integrity & Experiment Tracking

## 1. No README Drift

- `README.md` is the authoritative specification of the Backout Backprop architecture, neuron and synapse equations, and biological/control invariants.
- Code in `experiments/` must not silently drift away from `README.md`. In particular:
  1. **Non-negative neuron outputs & paired opponent channels:** Every neuron output is non-negative ($y_j = a_j \operatorname{ReLU}(u_j - \theta_j)$), and every dendrite is threshold-gated ($q_{ij} = \operatorname{ReLU}(w_{ij} x_i - b_{ij})$). Signed quantities (such as frame residuals $\widehat{\Delta x} = \widehat{\Delta x}^+ - \widehat{\Delta x}^-$ or sensory prediction residuals) must be represented by paired positive (`+ve`) and negative (`-ve`) channels—never by bypassing somatic ReLUs or discarding the negative half of a signal.
  2. **Synaptic eligibility:** Only connections that actually participated during the forward pass ($q_{ij} > 0$) are eligible for weight/bias updates and backward credit propagation.
  3. **Local gain & activity regulation:** Maintain per-neuron correction-persistence gain adaptation ($p_j[t]$ modulating $K_{P,w,j}$ and $K_{P,b,j}$), bounded fast/slow BCM activity homeostasis ($S_j$ clamped relative to calibrated baseline), and bounded synaptic weights ($w_{ij} \le 1.0$).
  4. **Interleaved microcolumn inputs:** Multi-channel spatial inputs into local microcolumns must be pixel-interleaved rather than block-concatenated.
  5. **Reuse shared primitives in `experiments/common/` (no duplicate neuron/plasticity code):** All experiments (`moving_dot`, `pong`, `video`) must import and call the shared layer, neuron, homeostasis, and local plasticity primitives in [`experiments/common/sparse_connections.py`](experiments/common/sparse_connections.py) (`SparseConnectionLayer`, `OpponentFeedbackLayer`, `TwoInputComparatorLayer`, `integrate_sparse_layer`, `forward_sparse_layer`, `apply_purkinje_basket_wta`, `count_coordinates`, `build_spatial_mask`) and [`experiments/common/adaptive_correction.py`](experiments/common/adaptive_correction.py) (`PICorrection`, `apply_soft_weight_update_`, `update_bcm_activity`, `update_correction_gains`, `calibrate_bcm_state`, `backout_sparse_layer`) rather than copy-pasting or re-implementing them per experiment.
- Do not introduce ad-hoc architectural hacks that contradict `README.md`. If an intentional architectural change is proposed, discuss it with the user first and update `README.md` in lockstep once verified and approved.

## 2. Mandatory Experiment Tracking Markdown

- Whenever an experimental campaign, ablation, or hyperparameter sweep is in progress, maintain a dedicated experiment tracking markdown file in the repository root (e.g., `EXPERIMENT_PONG_V1_CEREBELLAR.md`).
- Before or immediately after running any variation, record:
  - **Variation ID & commit/baseline**
  - **Hypothesis & exact single-variable or controlled change**
  - **Command / configuration**
  - **Observed metrics** (e.g., Playfield `IntMSE %`, `IntRMS %`, `Hit Rate`, `Action Match`, `Wall Supp %`, `Lp / Lg Act %`, runtime)
  - **Decision** (Adopted / Rejected / Reverted)

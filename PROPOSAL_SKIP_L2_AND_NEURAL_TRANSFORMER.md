# Revised Architectural Proposal: Oriented V1 Microcolumns, Direct Subtractive Feedback, and Cerebellar Motor Control on 16×16 Pong

## 1. Why the Earlier Moving-Dot Cerebellar Premise Had Fatal Flaws

Experiments on `5×5` moving-dot prediction exposed three structural flaws in the earlier design:

1. **V1 was not faithfully modeled as oriented local edge detectors.** Using generic Gaussian blobs (`SparseConnectionLayer` over arbitrary patches) omitted what makes biological V1 microcolumns act like local spatial convolutions without weight sharing: each microcolumn in a `5×5` receptive field trims its dendritic connectivity along a **specific line axis/orientation** across `8–16` orientation channels per spatial neighborhood. (Second-order curve/corner composition in V2 would sit on top of V1, though V1 microcolumns alone suffice here.)
2. **The cerebellum is for motor control, not sensory pixel prediction.** Asking the Purkinje sheet $L_p$ to predict future visual pixels (`L_out -> L0[t+1]`) treated a motor-control circuit like a visual cortex. In biology, cortex builds sensory predictions while the cerebellum (`Lg -> Lp -> motor`) outputs **motor commands** trained by climbing-fiber motor error.
3. **Predictive feedback created redundant interleaved neurons instead of inhibiting the input signal.** `OpponentFeedbackLayer` doubled every column into an interleaved ON/OFF pair (`2k, 2k+1`) carrying delayed self-feedback. In predictive coding (Rao & Ballard), top-down feedback should **directly subtract/inhibit every neuron of the input signal itself**, suppressing predictable static/repeated input before it enters cortex so only unexpected sensory discrepancies propagate forward.

---

## 2. Revised 3-Part Architecture (`experiments/pong/`)

### Part A: Direct Per-Neuron Subtractive Feedback (`DirectFeedbackLayer`)

- Instead of duplicating sensory neurons into interleaved `[2k, 2k+1]` pairs, each sensory neuron $i \in \{0 \dots N-1\}$ (`16×16 = 256` pixels) directly receives top-down inhibitory prediction $\hat{x}_i[t]$ learned from V1:
  $$e_i[t] = x_i[t] - w^{\mathrm{fb}}_i \hat{x}_i[t], \qquad r_i[t] = \operatorname{ReLU}(e_i[t]).$$
- Static features (walls and stationary paddle) are cancelled directly at the input neurons, while moving ball pixels and paddle motion edges survive inhibition and drive V1.

### Part B: Faithful V1 Microcolumns with Oriented Line Connectivity (`OrientedV1Microcolumns`)

- Over each local `5×5` window of the `16×16` field, create `C` microcolumns (`C = 8` or `16` orientation channels) inside a single unshared `SparseConnectionLayer`.
- **No weight sharing**: each neuron owns independent sparse weights, biases, and PI traces.
- **Line-shaped connectivity trimming**: for microcolumn orientation $\theta_c = \pi c / C$, retain only synapses inside the `5×5` patch whose perpendicular distance to the axis $\theta_c$ is $\le 0.65$ pixels (a 1-pixel-wide oriented line of length `5`). Thus `8–16` microcolumns per patch act as unshared local oriented line/motion detectors.
- **Local Rao & Ballard prediction**: V1 projects back (`V1 -> Input`) via a local prediction head $\hat{x}[t+1]$ updated from sensory prediction error $(x[t] - \hat{x}[t])$ using Backout Backprop, directly feeding the top-down inhibitory cancellation loop above.

### Part C: Cerebellar Motor Control on `16×16` Pong (`Lg -> Lp -> Left/Right`)

- **Task**: Deterministic self-contained `16×16` single-player Pong (3 reflecting walls, moving ball, bottom paddle moved **Left / Stay / Right**).
- **Cerebellar inputs**: Cortical oriented V1 features + recent sensory temporal activity + motor efference copy (`prev_left, prev_right`) project into a sparse high-dimensional granule expansion **`Lg`** (`SparseConnectionLayer` with calibration and EMA homeostasis).
- **Purkinje sheet **`Lp`**: Reads `Lg` with fixed inhibitory interneurons, EMA homeostasis, and connectivity-matched **basket-cell WTA lateral inhibition** ($r = 0.5\sqrt{\text{connectivity\_ratio}}$).
- **Motor output **`L_motor`**: Translates Purkinje activity into **2 opponent arrow-controller channels**: `[Left, Right]`. The paddle moves left when `Left > Right + deadzone` and right when `Right > Left + deadzone`.
- **Climbing-fiber error (no autograd)**: At each step, lateral intercept error between the ball and paddle (`paddle_cx - ball_x` for `Left`, `ball_x - paddle_cx` for `Right`, active especially when the ball approaches the paddle) updates `L_motor -> Lp -> Lg` via local `apply_soft_weight_update_` and `PICorrection`.

---

## 3. Success Criteria

1. **Direct feedback suppression**: Static `16×16` Pong walls are suppressed on input neurons (`DirectFeedbackLayer`) without doubling the input layer into interleaved neurons.
2. **Line-mask specialization**: `OrientedV1Microcolumns` trims connections strictly along oriented `5×5` lines (`0` weights outside line masks) with no weight sharing.
3. **Motor control learning**: On `16×16` Pong without autograd, the cerebellar controller (`Lg -> Lp -> Left/Right`) learns from online rallies to track and bounce the ball significantly above untrained/random baseline hit rate (`>80%` catch/return rate and longer rallies), verified with unit tests and a trajectory GIF.

---

## 4. Future Experiment: Dopaminergic Reward Checkpointing & Rollback

While the current motor circuit uses fast glutamatergic/climbing-fiber error (`target_motor - motor_out`), `16×16` Pong provides sparse scalar **dopamine events**:

- **Positive burst above tonic** (`reward > 0`): paddle hits/returns the ball (`info.hit`).
- **Dip below tonic** (`reward < 0`): paddle misses the ball (`info.miss`).

A future experiment can add a dopaminergic neuromodulatory gate alongside local plasticity:

1. **Checkpoint good weights on positive dopamine bursts** (or rising rally/hit streaks between positive events).
2. **Detect policy/performance degradation** on negative dopamine events below tonic baseline (e.g. consecutive misses or drop in rolling hit rate relative to the checkpointed baseline).
3. **Rollback to the last checkpointed weights** while preserving exploration noise or adjusting plasticity gain, protecting good motor policies from destructive weight drift.

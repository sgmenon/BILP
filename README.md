# Backout Backprop

Backout Backprop is a computational hypothesis for how a biologically inspired neural network can learn continuously from local mechanisms—without automatic differentiation, backpropagation through time, or a separate feedback network.

Learning operates directly over the sparse forward graph using recorded presynaptic/postsynaptic activity, connection-local eligibility and memory traces, neuron-owned homeostatic regulation, and a signed error signal that propagates backward through the same physical connections.

> **Research disclaimer:** This repository is research code. Biological terms describe computational inspiration and explicit hypotheses, not claims that cortex or cerebellum literally implements these equations. Experiment-specific hyperparameters, benchmark runs, and CLI recipes live in the dedicated experiment logs linked in the [Repository Guide](#9-repository-guide--experiment-logs).

---

## 1. Connectivity & State Ownership

A Backout Backprop network is a directed sparse graph of neurons:

- **Many-to-many sparse wiring:** Each postsynaptic neuron $j$ receives signals from a set of incoming presynaptic connections $i \in \mathcal{E}_{\mathrm{in}}(j)$ (multiple incoming dendrites), and each presynaptic neuron $i$ fans out to multiple postsynaptic targets $j \in \mathcal{E}_{\mathrm{out}}(i)$.
- **Fixed Dale's-law signs:** Every presynaptic neuron $i$ has a fixed outgoing sign $s_i \in \{+1, -1\}$ (excitatory or inhibitory). Weights themselves remain strictly positive, so a connection can never flip sign during learning.
- **Non-negative signals & paired opponent channels:** Every neuron output is non-negative ($y_j \ge 0$), and every dendritic contribution is non-negative ($q_{ij} \ge 0$). Any signed physical quantity—such as a frame prediction residual $\widehat{\Delta x} = \widehat{\Delta x}^+ - \widehat{\Delta x}^-$ or an opponent motor command—is represented by paired positive (`+ve`) and negative (`-ve`) channels rather than by negative neuron outputs.
- **Local state separation:**

| Owner                       | State Variables                                                                                                                                                                   | Role                                                                                              |
| :-------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------ |
| **Per synapse $(i \to j)$** | Weight $w_{ij} \in [w_{\min}, w_{\max}]$, dendritic bias $b_{ij} \ge 0$, leaky integral $I_{ij} \in [-I_{\max}, I_{\max}]$                                                        | Forward efficacy, local coincidence gate, slow maintenance trace                                  |
| **Per neuron $j$**          | Output gain $a_j > 0$, somatic AIS threshold $\theta_j$, fast/slow squared-activity EMAs $(F_j, S_j)$, adaptive proportional gains $(K_{P,w,j}, K_{P,b,j}, K_{P,\mathrm{AIS},j})$ | Somatic excitability, homeostatic set-point, shared correction-persistence & metaplasticity gains |

All shared primitives implementing these equations live in [`experiments/common/sparse_connections.py`](experiments/common/sparse_connections.py) and [`experiments/common/adaptive_correction.py`](experiments/common/adaptive_correction.py).

---

## 2. Forward Pass: Synapse & Neuron Equations

Throughout these equations, $i$ indexes a presynaptic source neuron with recorded activity $x_i[t] \ge 0$, and $j$ indexes a postsynaptic target neuron.

### Dendritic gate (per synapse)

Each incoming dendrite $(i \to j)$ gates its weighted input against a non-negative local threshold $b_{ij} \ge 0$:

$$
q_{ij}[t] = \operatorname{ReLU}\!\left(w_{ij}\, x_i[t] - b_{ij}\right) \ge 0.
$$

A connection **participated** in the forward pass—and is therefore **eligible** for plasticity and backward credit propagation—if and only if its dendritic contribution is strictly positive:

$$
m_{ij}[t] = \mathbb{1}\!\left[q_{ij}[t] > 0\right] \in \{0, 1\}.
$$

### Somatic integration & activation (per neuron)

Postsynaptic neuron $j$ sums its signed dendritic contributions and applies its somatic axon-initial-segment (AIS) threshold $\theta_j$ and output gain $a_j$:

$$
u_j[t] = \sum_{i \in \mathcal{E}_{\mathrm{in}}(j)} s_i\, q_{ij}[t],
\qquad
y_j[t] = a_j \operatorname{ReLU}\!\left(u_j[t] - \theta_j\right) \ge 0.
$$

- **Weight & bias bounds:** Connection weights are bounded to $[w_{\min}, w_{\max}]$ with $w_{\min} > 0$ and $w_{\max} = 1.0$; dendritic biases satisfy $b_{ij} \ge 0$.
- **Somatic threshold $\theta_j$:** Ordinary excitatory-driven neurons use $\theta_j \ge 0$ (no upper clamp). Tonically active pacemaker neurons use a negative resting threshold $\theta_j < 0$ (see [Tonic Pacemaker Neurons](#tonic-pacemaker-neurons)).
- **Neuron output gain $a_j$:** Explicit in both the forward pass and drive-correction scaling ($d_j = e_j / a_j$), currently held at $a_j = 1$ in active implementations. There is no hard upper output clamp on $y_j$.

---

## 3. Post-Synaptic Plasticity: Dendritic PI Bias (STP) & Soft-Bounded Weights

When postsynaptic neuron $j$ receives a signed correction signal $e_j[t]$ (either external error at a terminal layer or propagated credit from downstream layers), it first converts the output-space correction into somatic drive space by dividing by its positive output gain $a_j > 0$:

$$
d_j[t] = \frac{e_j[t]}{a_j} \qquad \bigl(\text{implemented defensively as } \tfrac{e_j[t]}{\max(a_j, 10^{-12})}\bigr).
$$

Because $a_j > 0$ by construction (and is presently locked at $a_j = 1$), $a_j$ cannot reach $0$; the $10^{-12}$ floor is strictly a defensive numerical guard.

### Per-dendrite correction & target-NLMS normalization

Each incoming synapse $(i \to j)$ receives a signed correction gated by its forward participation $m_{ij}[t]$ and normalized by the active presynaptic energy entering neuron $j$:

$$
\tilde{c}_{ij}[t] = s_i\, d_j[t]\, m_{ij}[t],
\qquad
Z_j[t] = \max\!\left(1.0,\; \sum_{k \in \mathcal{E}_{\mathrm{in}}(j)} m_{kj}[t]\, x_k[t]^2\right),
\qquad
c_{ij}[t] = \frac{\tilde{c}_{ij}[t]}{Z_j[t]}.
$$

Note that $c_{ij}[t]$ is **discontinuous** across the dendritic threshold $w_{ij} x_i[t] = b_{ij}$: an inactive synapse ($q_{ij}[t] = 0$) receives $c_{ij}[t] = 0$ and zero update.

### PI dendritic bias controller (short-term plasticity & leaky maintenance)

Each synapse owns a bounded leaky integral trace $I_{ij}[t]$ (analogous to slow maintenance memory) that accumulates persistent directional corrections and decays passively during inactivity:

$$
I_{ij}[t] = \operatorname{clip}\!\left(\lambda\, I_{ij}[t-1] + c_{ij}[t],\; -I_{\max},\; I_{\max}\right).
$$

The dendritic bias updates via a proportional–integral (PI) rule combining fast short-term proportional correction ($K_{P,b,j}[t]$) with the fixed integral gain ($K_{I,b}$):

$$
\Delta b_{ij}[t] = K_{P,b,j}[t]\, c_{ij}[t] + K_{I,b}\, I_{ij}[t],
\qquad
b_{ij} \leftarrow \max\!\left(0,\; b_{ij} - \Delta b_{ij}[t]\right).
$$

Crucially, **$K\_{P,b,j}[t]$ and $K\_{P,w,j}[t]$ are not fixed constants**—they adapt online per neuron from correction persistence (Section 4). $K_{I,b}$ remains fixed.

### Soft-bounded dendritic weight update

After the bias step, only synapses that remain eligible ($m'_{ij}[t] = m_{ij}[t] \cdot \mathbb{1}[w_{ij} x_i[t] - b_{ij}^{\mathrm{new}} > 0]$) request a weight update:

$$
u_{ij}[t] = \frac{K_{P,w,j}[t]}{Z_j[t]}\, s_i\, d_j[t]\, x_i[t]\, m'_{ij}[t].
$$

Outward requests at the upper ceiling ($w_{ij} \ge w_{\max}$ with $u_{ij}[t] > 0$) are discarded. Remaining updates apply symmetrically soft-bounded multiplicative potentiation and depression so weights approach $w_{\min}$ and $w_{\max} = 1.0$ smoothly without crossing sign, dying irreversibly, or ratcheting upward under zero-mean noise:

$$
w_{ij} \leftarrow
\begin{cases}
w_{\max} - (w_{\max} - w_{ij})\exp\!\left(-\dfrac{u_{ij}[t]}{w_{\max} - w_{ij}}\right), & u_{ij}[t] > 0, \\[10pt]
w_{ij}\exp\!\left(\dfrac{u_{ij}[t]}{w_{ij}}\right), & u_{ij}[t] < 0,
\end{cases}
$$

clamped to $[w_{\min}, w_{\max}]$.

---

## 4. Neuron-Level Gain & Threshold Adaptation

While weights ($w_{ij}$), dendritic thresholds ($b_{ij}$), and integral traces ($I_{ij}$) belong to individual synapses, **proportional plasticity gains and somatic excitability belong to the postsynaptic neuron $j$**.

### Correction-persistence gain adaptation

Firing rate alone cannot tell whether a task correction is moving consistently toward a solution or oscillating across an overshoot. Before adding $c_{ij}[t]$ into $I_{ij}[t]$, neuron $j$ computes the cosine similarity $p_j[t]$ between its current incoming dendritic corrections and their decayed integral histories over eligible synapses:

$$
p_j[t] =
\frac{\sum_{i} c_{ij}[t]\, I_{ij}[t-1]}
{\sqrt{\left(\sum_{i} c_{ij}[t]^2\right)\left(\sum_{i} I_{ij}[t-1]^2\right)} + \epsilon_P}
\in [-1, +1].
$$

- $p_j[t] \approx +1$ when corrections stay in the same direction (accelerate learning).
- $p_j[t] \approx -1$ when corrections reverse sign (damp oscillation).
- $p_j[t] = 0$ when there is no usable history.

This single neuron-level persistence signal adapts both dendritic proportional gains shared across neuron $j$'s incoming synapses:

$$
K_{P,b,j}[t] = \operatorname{clip}\!\left(K_{P,b,j}[t-1] + \gamma\, K_{P,b,0}\, p_j[t],\; \nu_{\min} K_{P,b,0},\; \nu_{\max} K_{P,b,0}\right),
$$

$$
K_{P,w,j}[t] = \operatorname{clip}\!\left(K_{P,w,j}[t-1] + \gamma\, K_{P,w,0}\, p_j[t],\; \nu_{\min} K_{P,w,0},\; \nu_{\max} K_{P,w,0}\right),
$$

where $K_{P,b,0}$ and $K_{P,w,0}$ are initial gain scales, $\gamma$ is the adaptation rate, and $[\nu_{\min}, \nu_{\max}]$ are relative saturation bounds.

### Somatic gain & AIS threshold

- The somatic output gain $a_j$ scales the neuron's output ($y_j = a_j \operatorname{ReLU}(u_j - \theta_j)$) and inversely scales drive correction ($d_j = e_j / a_j$); it is presently held fixed at $a_j = 1$.
- The somatic AIS threshold $\theta_j$ is initialized during open-loop calibration (e.g., parameter-free 1-sigma init $\theta_j = \max(0, \mu_j + \sigma_j)$ on expansion layers) and regulated continuously by BCM-like homeostasis (Section 5).

---

## 5. BCM-Like Homeostatic Plasticity ($F_j, S_j$)

Each postsynaptic neuron $j$ regulates its long-run excitability by comparing two parallel exponential moving averages of its own squared output $y_j[t]^2$:

$$
F_j[t] = (1 - \alpha) F_j[t-1] + \alpha\, y_j[t]^2,
\qquad
S_j[t] = (1 - \beta) S_j[t-1] + \beta\, y_j[t]^2,
$$

where $F_j$ is the fast recent activity EMA ($\alpha \gg \beta$) and $S_j$ is the slower historical reference EMA, both initialized during calibration to the neuron's baseline mean squared activity $S_{j,0}$. To prevent slow target runaway over long runs, $S_j$ is clamped relative to its calibrated baseline:

$$
S_j[t] \leftarrow \operatorname{clip}\!\left(S_j[t],\; 0.5\, S_{j,0},\; 2.0\, S_{j,0}\right).
$$

### Homeostatic AIS gain & fan-in-scaled threshold drift

From $(F_j, S_j)$, neuron $j$ forms the dimensionless activity ratio $\rho_j$ and relative RMS deviation $\delta_{\mathrm{RMS},j}$:

$$
\rho_j[t] = \sqrt{\frac{F_j[t] + \epsilon_A}{S_j[t] + \epsilon_A}},
\qquad
\delta_{\mathrm{RMS},j}[t] = \operatorname{clip}\!\left(\frac{\sqrt{F_j[t] + 10^{-12}} - \sqrt{S_j[t] + 10^{-12}}}{\max(\sqrt{S_j[t] + 10^{-12}},\, 10^{-3})},\; -1,\; \delta_{\max}\right).
$$

1. **Neuron AIS plasticity gain ($K\_{P,\mathrm{AIS},j}$):** Overactivity ($\rho_j > 1$) lowers $K_{P,\mathrm{AIS},j}$; underactivity ($\rho_j < 1$) raises it:
   $$
   K_{P,\mathrm{AIS},j}[t] = \operatorname{clip}\!\left(K_{P,\mathrm{AIS},j}[t-1] + \beta\, K_{P,b,0}\, (1 - \rho_j[t]),\; \mu_{\min} K_{P,b,0},\; \mu_{\max} K_{P,b,0}\right).
   $$
2. **Fan-in-scaled threshold regulation:** Rather than using arbitrary per-layer drift constants, threshold drift scales with the layer's mean fan-in $\overline{K}_{\mathrm{in}} = E / N_{\mathrm{target}}$:
   - **Somatic AIS regulation** (applied to the single somatic threshold $\theta_j$, whose pre-activation fluctuations scale as $1/\sqrt{\overline{K}_{\mathrm{in}}}$ by the Central Limit Theorem):
     $$
     \theta_j \leftarrow \max\!\left(0,\; \theta_j + \frac{h_{\mathrm{som}}}{\sqrt{\overline{K}_{\mathrm{in}}}}\, K_{P,b,0}\, \delta_{\mathrm{RMS},j}[t]\right).
     $$
   - **Dendritic bias regulation** (applied across all $\overline{K}_{\mathrm{in}}$ incoming dendrites, so their summed somatic effect is $O(1)$):
     $$
     b_{ij} \leftarrow \max\!\left(0,\; b_{ij} + \frac{\sigma_{\mathrm{pol}}}{\overline{K}_{\mathrm{in}}}\, K_{P,b,0}\, \delta_{\mathrm{RMS},j}[t]\right),
     $$
     where $\sigma_{\mathrm{pol}} = +1$ for standard excitatory-dominated layers and $\sigma_{\mathrm{pol}} = -1$ for purely inhibitory inputs onto tonic neurons.

### Why BCM & proportional gains are shared per neuron (not per synapse)

A neuron's somatic voltage and calcium environment are shared across its dendritic arbor. Storing $(F_j, S_j)$ and $(K_{P,w,j}, K_{P,b,j}, K_{P,\mathrm{AIS},j})$ **per neuron** rather than per synapse:

- reduces state storage from $O(E)$ to $O(N)$ (two EMA scalars per neuron instead of two per connection);
- gives every incoming dendrite a coherent aggregate homeostatic signal while preserving connection-specific weights, biases, eligibility, and PI integrals;
- **empirically improved stability and accuracy** in ablations comparing neuron-shared vs. per-synapse BCM/gain ownership (documented in [JOURNAL.md](JOURNAL.md) and [MODEL_DEEP_DIVES.md](MODEL_DEEP_DIVES.md)).

---

## 6. Credit Assignment & Backward Error Propagation

### Terminal (output-layer) error

At any terminal layer where a physical target exists, the signed scalar error $e$ is split across paired non-negative opponent channels as $[+e, -e]$:

- **Sensory residual prediction:** $e_p = (x_p[t] - x_p[t-1]) - (\widehat{\Delta x}_p^+ - \widehat{\Delta x}_p^-)$, yielding $+e_p$ on the ON channel and $-e_p$ on the OFF channel.
- **Opponent motor control:** A signed directional error $e_{\mathrm{lat}}$ yields $[-e_{\mathrm{lat}}, +e_{\mathrm{lat}}]$ on `[Left, Right]` motor outputs.

### Hidden-layer credit propagation

At any layer, each incoming synapse $(i \to j)$ has already received its unnormalized, eligibility-gated signed drive request:

$$
\tilde{c}_{ij}[t] = s_i\, d_j[t]\, m_{ij}[t],
\qquad
d_j[t] = \frac{e_j[t]}{\max(a_j, 10^{-12})},
\qquad
m_{ij}[t] = \mathbb{1}\!\left[q_{ij}[t] > 0\right].
$$

Notice how $e_j[t]$ at neuron $j$ maps to each synapse:

1. $e_j[t]$ is divided by neuron gain $a_j$ to form $d_j[t]$ (the somatic drive adjustment needed at neuron $j$).
2. $d_j[t]$ is flipped by the source neuron's fixed sign $s_i \in \{+1, -1\}$ and gated discontinuously by $m_{ij}[t] = \mathbb{1}[q_{ij}[t] > 0]$.
3. For local weight/bias plasticity (Section 3), $\tilde{c}_{ij}[t]$ is normalized by target energy $Z_j[t]$ to give $c_{ij}[t] = \tilde{c}_{ij}[t] / Z_j[t]$.
4. To propagate credit backward to presynaptic neuron $i$, each active outgoing synapse $(i \to j)$ weights $\tilde{c}_{ij}[t]$ by its \**updated forward weight $w_{ij}$** and averages across all active, error-carrying outgoing edges, damped by the layer's mean valid weight $\bar{w}$ and gated by presynaptic activity $\mathbb{1}[x_i[t] > 0]$:

$$
e_i^{\mathrm{prev}}[t] =
\mathbb{1}\!\left[x_i[t] > 0\right] \cdot
\frac{\sum_{j \in \mathcal{E}_{\mathrm{out}}(i)} w_{ij}\, \tilde{c}_{ij}[t]}
{\bar{w} + \sum_{j \in \mathcal{E}_{\mathrm{out}}(i)} w_{ij}\, \mathbb{1}\!\left[|d_j[t]| > 10^{-6} \;\wedge\; m_{ij}[t] = 1\right]}.
$$

This propagated scalar $e_i^{\mathrm{prev}}[t]$ then becomes the target correction $e_j[t]$ for the preceding layer.

### Properties & open limitations

This is an explicit **local credit-assignment heuristic**, not backpropagation of exact gradients:

- No derivative chain or separate transpose feedback network is used; compute is linear in the number of physically present edges.
- Conflicting requests from multiple downstream targets are weight-averaged rather than summed unboundedly (the $\bar{w}$ denominator prevents single-edge blow-up).
- Any inactive edge ($q_{ij} = 0$) or silent presynaptic neuron ($x_i = 0$) receives zero credit.
- **Known open edge case (inhibitory dendritic gating):** Because $m_{ij} = \mathbb{1}[q_{ij} > 0]$ is discontinuous at $b_{ij}$, if an inhibitory ($s_i = -1$) synapse has its dendritic gate $b_{ij}$ pushed above $w_{ij} x_i$, it shuts off ($q_{ij} = 0$) and loses eligibility to lower $b_{ij}$ back down via error backout. In mixed E/I layers this is masked by excitatory inputs, whereas in purely inhibitory projections onto tonic neurons it can cause a one-way synaptic silencing ratchet (an active focus of ongoing investigation).

---

## 7. Architectural Building Blocks

Experiments in this repository compose networks from four reusable structural motifs built on the same neuron and plasticity equations above:

### V1-style unshared microcolumns (CNN-like local wiring)

- **2D Cartesian locality without weight sharing:** Each spatial patch hosts a bank of unshared oriented-line microcolumns (inspired by Hubel & Wiesel simple cells and local convolutional receptive fields [[18](#references)], generalized without sliding weight sharing). Multi-channel spatial inputs are **pixel-interleaved** rather than block-concatenated so every local microcolumn samples all channels at each pixel.
- **Direct per-neuron predictive subtraction ($L\_{\mathrm{fb}}$):** Following Rao & Ballard predictive coding [[19](#references)], top-down predictions $\hat{x}[t]$ directly inhibit every input neuron ($e[t] = x[t] - \hat{x}[t]$) via a fixed 1-to-1 comparator, exposing non-negative onset ($\operatorname{ReLU}(e[t])$) and over-prediction ($\operatorname{ReLU}(-e[t])$) residuals.
- **Discrete-time opponent temporal-difference feedback ($L_0$):** Paired ON/OFF column neurons combine current sensory input $x[t]$ with a one-step delayed column feedback state $f[t-1]$ of opposite sign, producing motion onset and offset transients without hardcoded frame subtraction:
  $$
  u_{2k}[t] = \sum_{i \in \mathcal{E}_{\mathrm{sens}}} q_{i,2k}[t] - q_{\mathrm{fb},2k}[t],
  \qquad
  u_{2k+1}[t] = q_{\mathrm{fb},2k+1}[t] - \sum_{i \in \mathcal{E}_{\mathrm{sens}}} q_{i,2k+1}[t],
  $$
  with $f_k[t]$ driven by uninhibited sensory activation normalized by calibrated feedback weight to prevent period-2 oscillation.

### Cerebellar / MPC-style expansion–bottleneck & sensorimotor bridges

- **Proximally connected sensorimotor bridge ($L\_{\mathrm{sm}}$):** Inspired by primate parietal / smooth-pursuit (`FEF_sem`) visuomotor transforms, $L_{\mathrm{sm}}$ bridges cortical visual features (`V1_3`) to motor coordinates using broader proximal locality than V1 (either a 2D retinotopic sheet or a 1D effector-axis strip with full-depth, axis-proximal receptive fields and lateral WTA). Its output sign is inhibitory ($-1$) when driving a tonic motor nucleus directly, or excitatory / paired ($\pm 1$) when feeding a cerebellum.
- **Granule expansion ($L_g$) & Purkinje bottleneck ($L_p$):** In cerebellar MPC mode, $L_g$ expands sensorimotor features and motor efference copy (`ZOH` $L_{\mathrm{motor}}[t-1]$) into a sparse high-dimensional representation (optionally pixel-interleaving 2D cortical features with vertically tiled 1D $L_{\mathrm{sm}}$) trained densely every frame via next-state prediction (`lg_pred`). Compressed, 100% inhibitory Purkinje cells ($L_p$) apply lateral basket-cell winner-take-all (WTA) competition before driving motor output [[12](#references)].

### Tonic pacemaker neurons

- **Negative somatic threshold ($\theta_j < 0$):** Setting $\theta_j = -1.0$ yields a resting baseline output $y_j = \operatorname{ReLU}(1.0 - \sum_i q_{ij}) \in [0, 1]$ under zero inhibition.
- **Antagonist motor control:** Paired tonic nuclei (e.g., `[Left, Right]`) rest symmetrically at `[1, 1]` (`Stay`) when uninhibited and move toward a direction when purely inhibitory Purkinje or $L_{\mathrm{sm}}$ afferents suppress the opposing channel—bounding motor outputs naturally in $[0, 1]$ without positive-feedback runaway.

### Conceptual system flow

```
Sensory Frame x[t] ──▶ (+)◀──(-)── Top-down prediction x̂[t]   [L_fb direct subtraction]
                        │
                        ▼  L_0 opponent motion transients + residual e[t]
                 V1_1 Microcolumns (unshared oriented local patches, pixel-interleaved)
                        │
                        ▼  local 2D or global visual integration
                      V1_2 (fan-in-scaled homeostasis)
                        │
                        ▼  1-to-1 V1_2[j]  ◀── ZOH L_motor[t-1] (efference copy)
                      V1_3 (motor-modulated cortical representation)
                        │
                        ├──▶ v1_pred ──▶ paired [Δx̂⁺, Δx̂⁻] next-frame residual
                        │
                        ▼  (proximal connectivity, lateral WTA)
                      L_sm (2D sheet or 1D effector strip)
                        │
        ┌───────────────┴───────────────────────┐
        │ Direct mode (100% I)                  │ Cerebellar MPC mode (E / paired ±1)
        │                                       ▼
        │                                     L_g (Granule expansion, predicts V1_3)
        │                                       │
        │                                       ▼
        │                                     L_p (100% I Purkinje, 2D basket WTA)
        └───────────────┬───────────────────────┘
                        ▼
                 L_motor [Left, Right] (Tonic pacemaker θ = -1.0, bounded [0, 1])
```

---

## 8. Biological Inspiration & Non-Equivalences

### Explicit hypotheses

- **Weight $w\_{ij}$ ↔ AMPA-mediated synaptic efficacy** [[15](#references)].
- **Dendritic bias $b\_{ij}$ ↔ local NMDA coincidence / excitability gate.**
- **Fast proportional correction ($K_P$) ↔ short-term glutamatergic teaching activation**, distinct from slower neuromodulatory consolidation (e.g., outcome-driven phasic dopamine anchoring motor weights [[4](#references), [5](#references), [6](#references)]).
- **Leaky integral trace $I\_{ij}$ ↔ slow H2S / protein-persulfidation maintenance** [[7](#references), [8](#references), [14](#references)].
- **Neuron-owned $(F_j, S_j)$ ↔ BCM-like metaplasticity & AIS homeostatic plasticity** [[13](#references), [16](#references), [17](#references)].
- **Correction-persistence $p_j[t]$:** An engineering control hypothesis for separating steady drift from oscillation; no molecular equivalence is claimed.
- **No $K_D$ term:** Calcium buffering (e.g., calbindin [[9](#references)]) motivates investigating derivative damping, but no $K_D$ term is currently implemented.

### Important non-equivalences

- The model does not claim that cortex or cerebellum executes these tensor operations or literal signed integrals.
- Fixed Dale's-law signs and synchronous discrete-time delayed feedback on $L_0$ are modeling abstractions, not biophysical membrane models.
- Next-frame pixel prediction is a controlled dense teaching signal for studying local credit assignment [[1](#references), [2](#references), [11](#references)], not a claim about the biological objective of the cerebellum.

---

## 9. Repository Guide & Experiment Logs

- [`experiments/common/`](experiments/common/): Shared sparse layers (`SparseConnectionLayer`, `OpponentFeedbackLayer`, `TwoInputComparatorLayer`, WTA, spatial masks) and local plasticity / homeostasis primitives (`PICorrection`, `backout_sparse_layer`, `update_bcm_activity`, `update_correction_gains`, `apply_soft_weight_update_`).
- [`experiments/pong/`](experiments/pong/): `16×16` Pong environment, cortical–sensorimotor–cerebellar controller, online training, and playback.
- [`experiments/moving_dot/`](experiments/moving_dot/): Single-dot, multi-dot physics, cerebellar predictive hierarchy, and ConvLSTM baseline benchmarks.
- [`experiments/video/`](experiments/video/): Physion and generic video prediction experiments.
- [`tests/`](tests/): Deterministic unit and integration tests (`pytest`).
- **Experiment tracking & design history:**
  - [Pong V1 & Cerebellar Experiment Log](EXPERIMENT_PONG_V1_CEREBELLAR.md)
  - [Research Journal](JOURNAL.md)
  - [Model Deep Dives](MODEL_DEEP_DIVES.md)
  - [Alternative Designs](ALTERNATIVE_DESIGNS.md)
  - [Unsuccessful Experiments](UNSUCCESSFUL_EXPERIMENTS.md)

---

## References

1. LeCun, Y. (2022). [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf).
2. Assran, M. et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
3. Lillicrap, T. P. et al. (2016). [Random Synaptic Feedback Weights Support Error Backpropagation for Deep Learning](https://www.nature.com/articles/ncomms13276).
4. Frémaux, N. & Gerstner, W. (2016). [Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules](https://doi.org/10.3389/fncir.2015.00085).
5. Gerstner, W. et al. (2018). [Eligibility Traces and Plasticity on Behavioral Time Scales](https://doi.org/10.3389/fncir.2018.00053).
6. Pignatelli, M. & Bonci, A. (2015). [Role of Dopamine Neurons in Reward and Aversion](https://doi.org/10.1016/j.neuron.2015.04.015).
7. Li, S. et al. (2017). [Activity-Dependent Sulfhydration Signal Controls NMDA-Receptor-Dependent Synaptic Plasticity](https://doi.org/10.1089/ars.2016.6936).
8. Giovinazzo, D. et al. (2021). [Hydrogen Sulfide Is Neuroprotective in Alzheimer's Disease](https://doi.org/10.1073/pnas.2017225118).
9. Schmidt, H. (2012). [Three Functional Facets of Calbindin D-28k](https://pmc.ncbi.nlm.nih.gov/articles/PMC3304297/).
10. Bear, D. M. et al. (2021). [Physion: Evaluating Physical Prediction from Vision in Humans and Machines](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/d09bf41544a3365a46c9077ebb5e35c3-Abstract-round1.html).
11. Bardes, A. et al. (2024). [V-JEPA: Latent Video Prediction](https://openreview.net/forum?id=WFYbBOEOtv).
12. Apps, R. & Garwicz, M. (2005). [Anatomical and Physiological Foundations of Cerebellar Information Processing](https://doi.org/10.1038/nrn1646).
13. Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). [Theory for the Development of Neuron Selectivity: Orientation Specificity and Binocular Interaction in Visual Cortex](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982).
14. Munteanu, C. et al. (2025). [Hydrogen Sulfide (H2S- or H2Sn-Polysulfides) in Synaptic Plasticity: Modulation of NMDA Receptors and Neurotransmitter Release in Learning and Memory](https://doi.org/10.3390/ijms26073131).
15. Turrigiano, G. G. (2008). [The Self-Tuning Neuron: Synaptic Scaling of Excitatory Synapses](https://doi.org/10.1016/j.cell.2008.10.008).
16. Grubb, M. S. & Burrone, J. (2010). [Activity-Dependent Relocation of the Axon Initial Segment Fine-Tunes Neuronal Excitability](https://doi.org/10.1038/nature09160).
17. Joseph, A. & Turrigiano, G. G. (2017). [All for One But Not One for All: Excitatory Synaptic Scaling and Intrinsic Excitability Are Coregulated by CaMKIV, Whereas Inhibitory Synaptic Scaling Is Under Independent Control](https://www.jneurosci.org/content/37/28/6778).
18. LeCun, Y. et al. (1989). [Backpropagation Applied to Handwritten Zip Code Recognition](https://doi.org/10.1162/neco.1989.1.4.541).
19. Rao, R. P. N. & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580).
20. Van Vreeswijk, C. & Sompolinsky, H. (1996). [Chaos in neuronal networks with balanced excitatory and inhibitory activity](https://doi.org/10.1126/science.274.5293.1724).

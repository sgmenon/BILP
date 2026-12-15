# BILP: Biologically Inspired Local Plasticity for continuous learning ANNs

BILP is a computational hypothesis that emulates how a biologically inspired neural network can learn continuously from local mechanisms—without gradient descent, automatic differentiation, backpropagation through time, or a separate feedback network.

Learning operates directly over the sparse forward graph using recorded presynaptic/postsynaptic activity, connection-local eligibility and memory traces, neuron-owned homeostatic regulation, and a signed error signal that propagates backward through the same physical connections.

> **Research disclaimer:** This repository is research code. Biological terms describe computational inspiration and explicit hypotheses, not claims that cortex or cerebellum literally implements these equations. Experiment-specific hyperparameters, benchmark runs, and CLI recipes live in the dedicated experiment logs linked in the [Repository Guide](#9-repository-guide--experiment-logs).

---

## 1. Connectivity & State Ownership

A BILP network is a directed sparse graph of neurons:

- **Many-to-many sparse wiring:** Each postsynaptic neuron $j$ receives signals from a set of incoming presynaptic connections $i \in \mathcal{E}_{\mathrm{in}}(j)$ (multiple incoming dendrites), and each presynaptic neuron $i$ fans out to multiple postsynaptic targets $j \in \mathcal{E}_{\mathrm{out}}(i)$.
- **Fixed sign classes ($s_i, E_i$):** Every source neuron $i$ has a fixed outgoing sign $s_i \in \{+1, -1\}$ and corresponding signed pull bound $E_i \in \{E_E, E_I\}$ ($E_E > 0$ excitatory ceiling, $E_I < 0$ inhibitory floor; neuroscience: _Dale's-law reversal potential_). Weights $w_{ij}$ and edge activations $g_{ij}$ remain strictly non-negative, so a connection can never flip sign during learning.
- **Non-negative signals & paired opponent channels:** Every neuron output is non-negative ($y_j \ge 0$), and every gated edge activation is non-negative ($g_{ij} \ge 0$). Any signed physical quantity—such as a frame prediction residual $\widehat{\Delta x} = \widehat{\Delta x}^+ - \widehat{\Delta x}^-$ or an opponent motor command—is represented by paired positive (`+ve`) and negative (`-ve`) channels rather than by negative neuron outputs.
- **Local state separation:**

| Owner                              | State Variables                                                                                                                                                                                                                     | Role                                                                                                                                                      |
| :--------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Per edge / synapse $(i \to j)$** | Weight $w_{ij} \in [w_{\min}, w_{\max}]$, edge bias $b_{ij} \ge 0$ ($b_{ij} \equiv 0$ if $s_i \le 0$), elastic / integral trace $I_{ij} \in [-I_{\max}, I_{\max}]$                                                                  | Forward weight, excitatory gating bias (locked to $0$ on inhibitory edges), uncommitted short-term plasticity / integral trace                            |
| **Per neuron $j$**                 | Output gain $a_j > 0$, baseline pre-activation $u_{\mathrm{rest},j}$, neuron bias/threshold $\theta_j$, fast/slow squared-activity EMAs $(F_j, S_j)$, filtered drive trace $\bar{d}_j$, proportional gains $(K_{P,w,j}, K_{P,b,j})$ | Output scaling, default resting output, neuron threshold, homeostatic activity target, derivative damping, fixed nominal (or ablation-adapted) step gains |

All shared primitives implementing these equations live in [`experiments/common/sparse_connections.py`](experiments/common/sparse_connections.py) and [`experiments/common/adaptive_correction.py`](experiments/common/adaptive_correction.py).

---

## 2. Forward Pass: Synapse & Neuron Equations

Throughout these equations, $i$ indexes a presynaptic source neuron with recorded activity $x_i[t] \ge 0$, and $j$ indexes a postsynaptic target neuron.

### Gated edge activation (per connection; _dendritic conductance_)

Each incoming connection $(i \to j)$ computes a non-negative, bias-gated edge activation $g_{ij}[t]$ from source output $x_i[t] \ge 0$, weight $w_{ij}$, and edge bias $b_{ij}$:

$$
g_{ij}[t] = \mathrm{ReLU}\left(w_{ij}\, x_i[t] - b_{ij}\right) \ge 0,
\qquad
\text{with }
\begin{cases}
b_{ij} \ge 0 \text{ (plastic)} & \text{if } s_i > 0 \text{ (excitatory)}, \\
b_{ij} \equiv 0 \text{ (locked)} & \text{if } s_i \le 0 \text{ (inhibitory / GABA}_A\text{)}.
\end{cases}
$$

A connection **participated** in the forward pass—and is therefore **eligible** for plasticity and backward credit propagation—if and only if its edge activation is strictly positive:

$$
m_{ij}[t] = \mathbb{1}\left[g_{ij}[t] > 0\right] \in \{0, 1\}.
$$

Because inhibitory connections lock $b_{ij} \equiv 0$, any active inhibitory input ($x_i[t] > 0, w_{ij} \ge w_{\min} > 0$) remains eligible and cannot ratchet irreversibly shut.

### Divisively normalized neuron aggregation & activation (_conductance-based somatic integration_)

For a standard neuron, aggregation is simply the signed sum of active edges **divided by a local normalization term** $1 + \sum_i g_{ij}[t]$ (with a fixed global scale $E = 2$ so outputs can reach $1.0$ without saturating early), followed by a neuron threshold $\theta_j \ge 0$ and output gain $a_j > 0$:

$$
u_j[t] = \underbrace{\left(\sum_{i \in \mathcal{E}_{\mathrm{in}}(j)} s_i\, g_{ij}[t]\right)}_{\text{signed sum}} \;\cdot\; \underbrace{\frac{E}{1 + \sum_{i \in \mathcal{E}_{\mathrm{in}}(j)} g_{ij}[t]}}_{\text{divisive normalization}},
\qquad
y_j[t] = a_j \mathrm{ReLU}\left(u_j[t] - \theta_j\right) \ge 0.
$$

Adding the optional resting baseline $u_{\mathrm{rest},j}$ (used only for tonic pacemaker neurons, where $u_{\mathrm{rest},j} = 1$; otherwise $0$) and writing the anchor constant $g_L$ and signed bound $E_i = E\, s_i \in \{-E, +E\}$ explicitly gives the general form—mathematically identical to the steady-state conductance membrane equation [[21](#references)]:

$$
u_j[t] = \frac{g_L\, u_{\mathrm{rest},j} + \sum_{i \in \mathcal{E}_{\mathrm{in}}(j)} g_{ij}[t]\, E_i}{g_L + \sum_{i \in \mathcal{E}_{\mathrm{in}}(j)} g_{ij}[t]}
\qquad \text{(default global constants: } g_L = 1,\; E = 2\text{)}.
$$

This adds **zero learned parameters per synapse**: $g_L$ and $E$ are fixed global constants, $s_i \in \{+1, -1\}$ is the fixed sign of source neuron $i$, and $g_{ij}[t] = \mathrm{ReLU}(w_{ij} x_i[t] - b_{ij})$ uses the same $(w_{ij}, b_{ij})$ per edge.

**Definition of terms (ANN role & neuroscience equivalent):**

| Symbol                 | ANN Role                                                                                                                       | Neuroscience Term                                          | Typical Value / Range                                                         |
| :--------------------- | :----------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------- | :---------------------------------------------------------------------------- |
| $w_{ij}, b_{ij}$       | Connection weight and per-edge gating bias                                                                                     | Synaptic efficacy & local dendritic excitability threshold | $w_{ij} \in [w_{\min}, 1.0]$; $b_{ij} \ge 0$ (exc.), $b_{ij} \equiv 0$ (inh.) |
| $g_{ij}[t]$            | Non-negative gated edge activation $\mathrm{ReLU}(w_{ij} x_i - b_{ij})$                                                        | Synaptic conductance                                       | $\ge 0$                                                                       |
| $E_i \in \{E_E, E_I\}$ | Fixed signed ceiling/floor that edge $(i \to j)$ pulls $u_j$ toward                                                            | Synaptic reversal potential                                | $E_E > 0$ (e.g. $+2.0$), $E_I < 0$ (e.g. $-2.0$)                              |
| $g_L$                  | Baseline anchor weight in the weighted average (prevents division by zero and pulls inactive neurons to $u_{\mathrm{rest},j}$) | Membrane leak conductance                                  | $g_L > 0$ (e.g. $1.0$)                                                        |
| $u_{\mathrm{rest},j}$  | Default pre-activation when all incoming $g_{ij} = 0$                                                                          | Resting membrane potential                                 | $0.0$ (standard), $1.0$ (tonic pacemaker)                                     |
| $u_j[t]$               | Bounded pre-activation of neuron $j$ (convex combination of $u_{\mathrm{rest},j}$ and $\{E_i\}$)                               | Steady-state membrane potential                            | $[E_I, E_E]$ (for $u_{\mathrm{rest},j} \in [E_I, E_E]$)                       |
| $\theta_j$             | Neuron-level bias / activation threshold                                                                                       | Somatic AIS firing threshold                               | $\ge 0$                                                                       |
| $a_j, y_j[t]$          | Output scale factor and final non-negative neuron output                                                                       | Output gain & firing rate                                  | $a_j = 1.0$, $y_j[t] \ge 0$                                                   |

- **Built-in bounding (no upper clamp):** Because $u_j[t]$ is a weighted average of $u_{\mathrm{rest},j}$ and $\{E_i\}$, it is inherently bounded in $[E_I, E_E]$—as total active input $\sum_i g_{ij}$ grows, outputs saturate smoothly instead of exploding.
- **Resting baseline $u\_{\mathrm{rest},j}$ & neuron threshold $\theta_j$:** Standard sensory/cortical/expansion neurons use $u_{\mathrm{rest},j} = 0$ and $\theta_j \ge 0$. Tonically active pacemaker neurons set $u_{\mathrm{rest},j} > \theta_j$ (e.g., $u_{\mathrm{rest},j} = 1.0, \theta_j = 0$; see [Tonic Pacemaker Neurons](#tonic-pacemaker-neurons)).
- **Neuron output gain $a_j$:** Explicit in both the forward pass and backward drive scaling ($d_j = e_j / a_j$), currently held at $a_j = 1$ in active implementations.

---

## 3. Synaptic Fast Plasticity: Terminal Error, NLMS, PI Bias & Soft-Bounded Weights

We begin with the synaptic updates at a postsynaptic neuron $j$, starting from the clearest case: a **terminal (output) neuron** where a physical target directly defines a signed error $e_j[t]$.

### Terminal (output-layer) error $e_j[t]$

In predictive networks inspired by Rao & Ballard [[19](#references)], a module learns by predicting its own arriving sensory transitions—for example, predicting the frame-to-frame sensory change $\Delta x[t] = x[t] - x[t-1]$. Because all neurons are non-negative, the temporal opponent front-end $L_0$ splits arriving sensory changes into paired `ON` and `OFF` temporal-residual channels,

$$
\Delta x_p^+[t] = \mathrm{ReLU}\bigl(\Delta x_p[t]\bigr),
\qquad
\Delta x_p^-[t] = \mathrm{ReLU}\bigl(-\Delta x_p[t]\bigr),
$$

which naturally suppress static background pixels and enter the first cortical layer (`V1_1`) directly as a pixel-interleaved 2-channel stream. At the terminal predictor (`v1_pred`), subtracting the module's next-step output prediction $L_{\mathrm{out}}[t]$ (generated from the module's $t-1$ state as paired channels $[\widehat{\Delta x}_p^+[t],\; \widehat{\Delta x}_p^-[t]]$, with element $y_j[t] = L_{\mathrm{out},j}[t]$) from those arriving peripheral `L_0[t]` channels yields the signed per-channel teaching error,

$$
e_j[t] = L_{0,j}[t] - L_{\mathrm{out},j}[t],
\qquad
\text{i.e., } \bigl[\Delta x_p^+[t] - \widehat{\Delta x}_p^+[t],\; \Delta x_p^-[t] - \widehat{\Delta x}_p^-[t]\bigr].
$$

Unlike classical predictive-coding feedback loops that subtract $L_{\mathrm{out}}$ from $L_0$ before feeding the first layer [[19](#references)], canonical **V59** keeps `V1_1`'s sensory input as the clean 2-channel temporal-change stream $L_0[t]$ and uses $e_j[t]$ solely to drive synaptic plasticity. Subtracting predictions directly from sensory inputs drives forward currents toward zero as prediction accuracy improves (the vanishing-signal effect) and injects noisy early predictions back into `V1_1` (an opt-in 6-channel `[L0, err]` variant is also available via `--feedback-mode l0_and_err` and logged under `V59i` in [EXPERIMENT_PONG_V1_CEREBELLAR.md](EXPERIMENT_PONG_V1_CEREBELLAR.md)).

Computing the discrepancy **per channel** (rather than collapsing $\widehat{\Delta x}_p^+ - \widehat{\Delta x}_p^-$ into a single net difference) eliminates the co-saturation nullspace where both channels saturate high ($\widehat{\Delta x}_p^+ = \widehat{\Delta x}_p^- \approx E_E$) with zero net error, propagating local plasticity replay backward through `V1_3 -> V1_2 -> V1_1`. Section 6 derives how hidden (presynaptic) neurons obtain their error signal $e_j[t]$.

### Somatic drive conversion & filtered derivative damping (the D term of PID)

Once postsynaptic neuron $j$ (terminal or hidden) has its signed error signal $e_j[t]$, it converts $e_j[t]$ from output space into somatic drive space by dividing by its positive output gain $a_j > 0$ and applies a neuron-owned filtered derivative term ($K_D \ge 0$, equivalent up to scale to subtracting a decayed history trace $\alpha\, \bar{d}_j[t-1]$) to damp overshoot while sharpening transient error impulses:

$$
d_j^{\mathrm{raw}}[t] = \frac{e_j[t]}{a_j},
\qquad
d_j[t] = d_j^{\mathrm{raw}}[t] + K_D\bigl(d_j^{\mathrm{raw}}[t] - \bar{d}_j[t-1]\bigr) \quad (K_D = 0.25),
\qquad
\bar{d}_j[t] = 0.5\, \bar{d}_j[t-1] + 0.5\, d_j^{\mathrm{raw}}[t].
$$

Because $a_j > 0$ by construction (and is presently locked at $a_j = 1$), $a_j$ cannot reach $0$; the $10^{-12}$ floor in code is strictly a defensive numerical guard. Together with the proportional and integral terms at the synapses below, this completes the full Proportional–Integral–Derivative (PID) control loop.

### Per-synapse responsibility: driving-force sensitivity & NLMS normalization

Given a desired drive change $d_j[t]$ at postsynaptic neuron $j$, the network must apportion responsibility across all active incoming synapses $i \in \mathcal{E}_{\mathrm{in}}(j)$ in proportion to each edge's actual contribution.

First, differentiating the normalized weighted average $u_j[t]$ (Section 2) with respect to edge activation $g_{ij}[t]$ gives the exact local sensitivity (neuroscience: _driving-force sensitivity_):

$$
\sigma_{ij}[t] = \frac{\partial u_j[t]}{\partial g_{ij}[t]} = \frac{E_i - u_j[t]}{g_L + \sum_{k \in \mathcal{E}_{\mathrm{in}}(j)} g_{kj}[t]}.
$$

Notice that $\sigma_{ij}[t] > 0$ for excitatory edges ($E_E > u_j$) and $\sigma_{ij}[t] < 0$ for inhibitory edges ($E_I < u_j$), while smoothly attenuating as $u_j[t]$ approaches its ceiling/floor $E_i$. Gating by forward participation $m_{ij}[t] = \mathbb{1}[g_{ij}[t] > 0]$ gives each edge's unnormalized drive request $\tilde{c}_{ij}[t] = \sigma_{ij}[t]\, d_j[t]\, m_{ij}[t]$.

Second, because many active presynaptic inputs update simultaneously, applying unnormalized steps would cause their combined effect at neuron $j$ to scale with the total active input energy $\sum_k m_{kj}[t]\, x_k[t]^2$ and overshoot whenever many inputs fire strongly. Following **Normalized Least Mean Squares (NLMS)** adaptive filtering, each edge's correction is divided by the total active presynaptic energy entering neuron $j$ (floored at $1.0$ to prevent amplification on tiny inputs):

$$
\tilde{c}_{ij}[t] = \sigma_{ij}[t]\, d_j[t]\, m_{ij}[t],
\qquad
Z_j[t] = \max\left(1.0,\; \sum_{k \in \mathcal{E}_{\mathrm{in}}(j)} m_{kj}[t]\, x_k[t]^2\right),
\qquad
c_{ij}[t] = \frac{\tilde{c}_{ij}[t]}{Z_j[t]}.
$$

Note that $c_{ij}[t]$ is **discontinuous** across the dendritic threshold $w_{ij} x_i[t] = b_{ij}$: an inactive synapse ($g_{ij}[t] = 0$) receives $c_{ij}[t] = 0$ and zero update.

### Active-only elastic $K_I$ trace, excitatory bias & soft-bounded weights

Proportional gains $(K_{P,b,0}, K_{P,w,0})$ are held **fixed**. On active eligible synapses ($m_{ij}[t] = 1$, $c_{ij}[t] \ne 0$) in delayed-reward pathways where an elastic pullback gain $k_{I,\mathrm{el}} > 0$ is enabled (motor layers in Pong, $k_{I,\mathrm{el}} = 0.15$; dense supervised visual layers use $k_{I,\mathrm{el}} = 0$), each edge maintains a reversible uncommitted plasticity trace $I_{ij}$ updated **only on active edges** (zero passive sweep over inactive synapses):

$$
\Delta_{ij}[t] = c_{ij}[t] + k_{I,\mathrm{el}}\, I_{ij}[t-1],
\qquad
I_{ij}[t] = \mathrm{clip}\bigl(I_{ij}[t-1] - \Delta_{ij}[t],\; -I_{\max},\; I_{\max}\bigr),
$$

with $\Delta_{ij}[t] = c_{ij}[t]$ and zero trace update when $k_{I,\mathrm{el}} = 0$. Without confirming reward, subsequent active corrections unwind uncommitted steps back toward the pre-burst anchor ($I_{ij}$ is consolidated only when positive dopamine shrinks/resets the trace toward $0$, Section 5). (Legacy `PICorrection` accumulation with $K_{I,b} = 1.5\times 10^{-4}, \lambda = 0.99$ remains available for non-elastic moving-dot benchmarks and ablations.)

Excitatory dendritic biases ($s_i > 0$) update linearly from $\Delta_{ij}[t]$ while inhibitory edges lock $b_{ij} \equiv 0$:

$$
\Delta b_{ij}[t] = K_{P,b,0}\, \Delta_{ij}[t]\, \mathbb{1}[s_i > 0],
\qquad
b_{ij} \leftarrow \max\left(0,\; b_{ij} - \Delta b_{ij}[t]\right).
$$

### Soft-bounded dendritic weight update

Using the same shared step $\Delta_{ij}[t]$ and presynaptic activation $x_i[t]$, both excitatory NMDA and inhibitory $\mathrm{GABA}_A$ synapses compute a requested weight step:

$$
\mu_{ij}[t] = K_{P,w,0}\, \Delta_{ij}[t]\, x_i[t].
$$

Outward requests at the upper ceiling ($w_{ij} \ge w_{\max}$ with $\mu_{ij}[t] > 0$) are discarded. Remaining updates apply symmetrically soft-bounded multiplicative potentiation and depression so weights approach $w_{\min}$ and $w_{\max} = 1.0$ smoothly without crossing sign, dying irreversibly, or ratcheting upward under zero-mean noise:

$$
w_{ij} \leftarrow
\begin{cases}
w_{\max} - (w_{\max} - w_{ij})\exp\left(-\dfrac{\mu_{ij}[t]}{w_{\max} - w_{ij}}\right), & \mu_{ij}[t] > 0, \\[8pt]
\max\!\left(w_{\min},\; w_{ij}\exp\left(\dfrac{\mu_{ij}[t]}{w_{ij}}\right)\right), & \mu_{ij}[t] \le 0.
\end{cases}
$$

Crucially, proportional gains $(K_{P,b,0}, K_{P,w,0})$ never run away; short-term labile changes live purely in the active-only elastic trace $I_{ij}$ while neuron-owned homeostatic signals $(F_j, S_j)$ regulate global excitability (Sections 4–5).

---

## 4. Neuron-Level Homeostasis: BCM-Like Plasticity ($F_j, S_j$)

Moving from individual synapses to the host postsynaptic neuron $j$, we first cover the homeostatic activity signals that regulate both the neuron's somatic firing threshold $\theta_j$ and the shared baseline drift on its excitatory dendritic biases $b_{ij}$.

Each postsynaptic neuron $j$ regulates its long-run excitability by comparing two parallel exponential moving averages of its own squared output $y_j[t]^2$:

$$
F_j[t] = (1 - \alpha) F_j[t-1] + \alpha\, y_j[t]^2,
\qquad
S_j[t] = (1 - \beta) S_j[t-1] + \beta\, y_j[t]^2,
$$

where $F_j$ is the fast recent activity EMA ($\alpha \gg \beta$) and $S_j$ is the slower historical reference EMA, both initialized during calibration to the neuron's baseline mean squared activity $S_{j,0}$. To prevent slow target runaway over long runs, $S_j$ is clamped relative to its calibrated baseline:

$$
S_j[t] \leftarrow \mathrm{clip}\left(S_j[t],\; 0.5\, S_{j,0},\; 2.0\, S_{j,0}\right).
$$

### Fan-in-scaled homeostatic threshold drift

From $(F_j, S_j)$, neuron $j$ forms its clipped relative RMS activity deviation $\delta_{\mathrm{RMS},j}[t]$:

$$
\delta_{\mathrm{RMS},j}[t] = \mathrm{clip}\left(\frac{\sqrt{F_j[t] + 10^{-6}} - \sqrt{S_j[t] + 10^{-6}}}{\sqrt{S_j[t] + 10^{-6}}},\; -1,\; \delta_{\max}\right).
$$

Rather than using arbitrary per-layer drift constants, homeostatic threshold drift scales with the layer's mean fan-in $\overline{K}_{\mathrm{in}} = E / N_{\mathrm{target}}$:

- **Somatic AIS regulation** (applied to the single somatic threshold $\theta_j$, whose pre-activation fluctuations scale as $1/\sqrt{\overline{K}_{\mathrm{in}}}$ by the Central Limit Theorem):
  $$
  \theta_j \leftarrow \max\left(0,\; \theta_j + \frac{h_{\mathrm{som}}}{\sqrt{\overline{K}_{\mathrm{in}}}}\, K_{P,b,0}\, \delta_{\mathrm{RMS},j}[t]\right).
  $$
- **Dendritic bias regulation** (applied across all $\overline{K}_{\mathrm{in}}$ excitatory incoming dendrites, with $b_{ij} \equiv 0$ preserved on inhibitory edges):
  $$
  b_{ij} \leftarrow \max\left(0,\; b_{ij} + \frac{1}{\overline{K}_{\mathrm{in}}}\, K_{P,b,0}\, \delta_{\mathrm{RMS},j}[t]\right) \cdot \mathbb{1}[s_i > 0].
  $$
  For inhibitory synapses ($s_i < 0$), $b_{ij}$ remains locked at $0$; in tonic motor nuclei driven purely by $\mathrm{GABA}_A$ inhibition, resting drive is governed smoothly by $u_{\mathrm{rest},j}$ and inhibitory weights $w_{ij}$.

### Why BCM & proportional gains are shared per neuron (not per synapse)

A neuron's somatic voltage and calcium environment are shared across its dendritic arbor. Storing $(F_j, S_j)$ and $(K_{P,w,j}, K_{P,b,j})$ **per neuron** rather than per synapse:

- reduces state storage from $O(E)$ to $O(N)$ (two EMA scalars per neuron instead of two per connection);
- gives every incoming dendrite a coherent aggregate homeostatic signal while preserving connection-specific weights, biases, eligibility, and PI integrals;
- **empirically improved stability and accuracy** in ablations comparing neuron-shared vs. per-synapse BCM/gain ownership (documented in [JOURNAL.md](JOURNAL.md) and [MODEL_DEEP_DIVES.md](MODEL_DEEP_DIVES.md)).

---

## 5. Outcome-Driven Dopamine Consolidation (Synaptic Tagging & Capture)

While BCM homeostasis keeps each neuron's firing rate within its operating window, proportional gains $(K_{P,b,0}, K_{P,w,0})$ remain **fixed**—eliminating metaplastic $K_P$ runaway and arbitrary upper/lower gain clamps. Long-term stabilization instead operates directly on the uncommitted elastic plasticity trace $I_{ij}$ from Section 3.

### Positive-dopamine capture of uncommitted traces

In the delayed-reward motor pathway ($k_{I,\mathrm{el}} = 0.15$), local miss/bounce corrections move weights and biases immediately while loading $I_{ij} \leftarrow I_{ij} - \Delta_{ij}$. Without confirming reward, active re-visits pull back at rate $k_{I,\mathrm{el}}$, decaying uncommitted changes toward their pre-burst baseline. When an impact event produces a positive outcome surprise ($\delta_{\mathrm{DA}}^{\mathrm{mot}} > 0$), uncommitted traces are shrunk toward zero so the realized changes are permanently **captured**:

$$
I_{ij} \leftarrow \max\bigl(0,\; 1 - \delta_{\mathrm{DA}}\bigr)\, I_{ij}
\qquad \text{(when } \delta_{\mathrm{DA}} > 0 \text{ and } k_{I,\mathrm{el}} > 0\text{)}.
$$

- **Motor surprise (Pong impact events):** $\delta_{\mathrm{DA}}^{\mathrm{mot}} = +0.6$ on a paddle hit (shrinking $I_{ij} \leftarrow 0.4\, I_{ij}$, locking in recent adjustments), and $\delta_{\mathrm{DA}}^{\mathrm{mot}} = -\bigl(0.15 + 0.45\,\min(1, |e_{\mathrm{imp}}| / 5.0)\bigr) < 0$ on a miss (no consolidation, leaving uncommitted traces elastic so subsequent active visits can unwind or revise them).
- **Dense supervised vision ($k\_{I,\mathrm{el}} = 0$):** Visual layers receive exact frame-to-frame pixel errors every step and therefore keep $k_{I,\mathrm{el}} = 0$ (zero `I_{ij}` overhead and zero global scalar visual-dopamine broadcast).
- **Ablation alternatives:** Fixed-$K_P$ without consolidation (`C10b`, $\delta_{\mathrm{DA}}$ capture disabled), pure fixed-$K_P$ without elastic $K_I$ (`C11`, $k_{I,\mathrm{el}} = 0$), and local cosine-similarity $K_P$ adaptation (`C10a`, persistence $p_j[t] \in [-1, +1]$) are retained in `experiments/paper1_ablations.py` as controlled baselines (see `PAPER1_ABLATIONS.md`).

### Somatic gain & calibrated AIS threshold

- The somatic output gain $a_j$ scales the neuron's output ($y_j = a_j \mathrm{ReLU}(u_j - \theta_j)$) and inversely scales somatic drive conversion ($d_j^{\mathrm{raw}} = e_j / a_j$, Section 3); it is presently held fixed at $a_j = 1$.
- The somatic AIS threshold $\theta_j$ is initialized during open-loop calibration (e.g., parameter-free 1-sigma init $\theta_j = \max(0, \mu_j + \sigma_j)$ on expansion layers) and regulated continuously by BCM-like homeostasis (Section 4).

---

## 6. Hidden-Layer Credit Assignment ($e_j$)

Section 3 started from a terminal neuron whose signed error $e_j[t]$ is observed directly and showed how any neuron converts $e_j[t] \to d_j[t]$. We now derive how hidden (presynaptic) neurons obtain their error signal $e_j[t]$.

### Hidden-layer backward credit propagation (deriving $e_i^{\mathrm{prev}}[t]$)

At any postsynaptic layer, each incoming synapse $(i \to j)$ has already formed its unnormalized, eligibility-gated signed drive request $\tilde{c}_{ij}[t] = \sigma_{ij}[t]\, d_j[t]\, m_{ij}[t]$ and updated its forward weight $w_{ij}$ (Section 3). To assign credit backward to presynaptic neuron $i$, each active outgoing synapse $(i \to j)$ weights $\tilde{c}_{ij}[t]$ by its \**updated forward weight $w_{ij}$** and takes a strictly neuron-local weighted average across all active outgoing edges ($m_{ij}[t] = 1$, including satisfied zero-error edges where $\tilde{c}_{ij}[t] = 0$), gated by presynaptic activity $\mathbb{1}[x_i[t] > 0]$:

$$
e_i^{\mathrm{prev}}[t] =
\mathbb{1}\left[x_i[t] > 0\right] \cdot
\frac{\sum_{j \in \mathcal{E}_{\mathrm{out}}(i)} w_{ij}\, \tilde{c}_{ij}[t]}
{\sum_{j \in \mathcal{E}_{\mathrm{out}}(i)} w_{ij}\, m_{ij}[t]}.
$$

This propagated scalar $e_i^{\mathrm{prev}}[t]$ becomes the correction signal $e_j[t]$ for the preceding layer (and evaluates to $0$ when no outgoing edge is active).

### Properties & open limitations

This is an explicit **local credit-assignment heuristic**, not gradient descent or backpropagation of exact gradients:

- No automatic differentiation chain, BPTT tape, or separate transpose feedback network is required; compute is linear in the number of physically present edges $O(|\mathcal{E}|)$.
- Conflicting requests from multiple downstream targets are strictly neuron-locally weight-averaged rather than summed unboundedly—any active downstream target whose error is zero ($\tilde{c}_{ij}[t] = 0$) still contributes $w_{ij}$ to the denominator, preventing blow-up across layers without requiring a layer-global mean weight $\bar{w}$.
- Any inactive edge ($g_{ij} = 0$) or silent presynaptic neuron ($x_i = 0$) receives zero credit.
- **Weight-symmetry caveat:** While this rule removes all layer-global scalars ($\bar{w}$), it still reuses the symmetric forward weights $w_{ij}$ to weight backward credit (it does not eliminate weight transport [[3](#references)]). Replacing $w_{ij}$ with asymmetric feedback weights is left to future work.
- **No inhibitory silencing ratchet:** Because inhibitory ($\mathrm{GABA}_A$) synapses lock $b_{ij} \equiv 0$, any active presynaptic inhibitory input ($x_i > 0, w_{ij} \ge w_{\min} > 0$) keeps $m_{ij} = 1$ and remains free to potentiate or depress symmetrically without shutting off permanently.
- **Asymptotic reversal ceiling:** Because equilibrium potential $u_j$ is strictly bounded within $[E_I, E_E]$, reversal potentials must exceed maximum target output magnitude (e.g., $E_E = +2.0, E_I = -2.0$ for targets in $[-1, +1]$) so outputs do not saturate early.

---

## 7. Architectural Building Blocks

Experiments in this repository compose networks from four reusable structural motifs built on the same neuron and plasticity equations above:

### V1-style unshared microcolumns (CNN-like local wiring)

- **2D Cartesian locality without weight sharing:** Each spatial patch hosts a bank of unshared oriented-line microcolumns (inspired by Hubel & Wiesel simple cells and local convolutional receptive fields [[18](#references)], generalized without sliding weight sharing). Multi-channel spatial inputs are **pixel-interleaved** (`[L0_on, L0_off]` per pixel) rather than block-concatenated so every local microcolumn samples both ON and OFF polarities at each pixel.
- **Discrete-time opponent temporal-difference feedback ($L_0$):** Paired `ON`/`OFF` column neurons combine current sensory input $x[t]$ with a one-step delayed column feedback state $f[t-1]$ of opposite sign, producing motion onset (`Δx⁺`) and offset (`Δx⁻`) transients without hardcoded frame subtraction and suppressing static walls cleanly before entering `V1_1`:
  $$
  u_{2k}[t] = \sum_{i \in \mathcal{E}_{\mathrm{sens}}} g_{i,2k}[t] - g_{\mathrm{fb},2k}[t],
  \qquad
  u_{2k+1}[t] = g_{\mathrm{fb},2k+1}[t] - \sum_{i \in \mathcal{E}_{\mathrm{sens}}} g_{i,2k+1}[t],
  $$
  with $f_k[t]$ driven by uninhibited sensory activation normalized by calibrated feedback weight to prevent period-2 oscillation. (For standalone differential hierarchies such as predictive moving-dot experiments, [`experiments/common/`](experiments/common/) also provides a pairwise `TwoInputComparatorLayer`.)

### Cerebellar / MPC-style expansion–bottleneck & sensorimotor bridges

- **Local stellate/basket-cell lateral inhibition (Eq. 3.1 `GABA_A` conductance, zero `softmax`):** Rather than a separate `argmax` or `exp()` softmax pass, local lateral competition acts directly as a fixed hyperpolarizing `GABA_A` conductance ($E_I$, $\gamma = 1.0$) driven by the mean pre-lateral firing rate $\bar{y}_{\mathcal{N}(j)}$ of active neighbors within a neuron's spatial radius (`L_sm` / `L_p`) or cortical minicolumn (`V1_3`):
  $$
  g_j^{\mathrm{lat}} = \gamma\,\bar{y}_{\mathcal{N}(j)},
  \qquad
  u_j = \frac{g_L u_{\mathrm{rest},j} + \sum_i g_{ij} E_i + g_j^{\mathrm{lat}} E_I}{g_L + \sum_i g_{ij} + g_j^{\mathrm{lat}}},
  \qquad
  y_j = a_j\,\mathrm{ReLU}(u_j - \theta_j).
  $$
  Isolated active neurons keep $100\%$ of their drive ($g_j^{\mathrm{lat}} = 0$), weaker co-active neighbors are smoothly hyperpolarized below threshold, and every layer in the model obeys the exact same Eq. 3.1 conductance equation. Because $\gamma$ is currently fixed (non-plastic) and evaluated in a single depth-1 pass over pre-lateral neighbor outputs $\bar{y}_{\mathcal{N}(j)}$ without sideways credit propagation, lateral inhibition does not introduce an algebraic loop or cyclic backward updates. A future direction is homeostatic inhibitory plasticity—using each neuron's BCM sliding-threshold state ($F_j$ vs. $S_j$) to drive a per-neuron $\gamma_j$ up on hot patches and down on quiet ones—though this is not currently needed because fan-in calibration and BCM homeostasis keep feedforward conductance stable near $\sim 1$ ($\approx g_L$) at these layers.
- **Proximally connected sensorimotor bridge ($L\_{\mathrm{sm}}$):** Inspired by primate parietal / smooth-pursuit (`FEF_sem`) visuomotor transforms, $L_{\mathrm{sm}}$ bridges cortical visual features (`V1_3`) to motor coordinates using broader proximal locality than V1 (either a 2D retinotopic sheet or a 1D effector-axis strip with full-depth, axis-proximal receptive fields and Eq. 3.1 lateral `GABA_A` competition). Its output sign is inhibitory ($-1$) when driving a tonic motor nucleus directly, or excitatory / paired ($\pm 1$) when feeding a cerebellum.
- **Granule expansion ($L_g$), Golgi feedback & Purkinje bottleneck ($L_p$):** In cerebellar MPC mode, $L_g$, next-state readout (`lg_pred`), and $L_p$ preserve **2D topographic Gaussian connectivity** ($\sigma = 0.25$ across 2D sheets; naturally uniform along $y$ when fed by 1D $L_{\mathrm{sm}}$). $L_g$ expands sensorimotor features and motor efference copy (`ZOH` $L_{\mathrm{motor}}[t-1]$) into a sparse high-dimensional representation trained densely every frame (`lg_pred`), with optional **delayed local Golgi-cell `GABA_A` feedback** (`--use-golgi`, $8\times 8$ local neighborhood pool $\to \sim 4$ glomeruli per granule cell) providing spatiotemporal divisive contrast inside Eq. 3.1. Compressed, 100% inhibitory Purkinje cells ($L_p$) apply lateral basket-cell `GABA_A` conductance before driving motor output [[12](#references)].

### Tonic pacemaker neurons

- **Positive resting baseline ($u\_{\mathrm{rest},j} > \theta_j$):** Setting $u_{\mathrm{rest},j} = 1.0$ with $\theta_j = 0$ yields a default output $y_j = u_{\mathrm{rest},j} = 1.0$ when all inputs are zero, smoothly pulled down toward $0$ as inhibitory edge activations $g_{ij}$ grow:
  $$
  u_j[t] = \frac{g_L\, u_{\mathrm{rest},j} + \sum_i g_{ij}[t]\, E_I}{g_L + \sum_i g_{ij}[t]},
  \qquad
  y_j[t] = a_j \mathrm{ReLU}(u_j[t]).
  $$
- **Antagonist motor control:** Paired tonic nuclei (e.g., `[Left, Right]`) rest symmetrically at `[1, 1]` (`Stay`) when uninhibited and move toward a direction when purely inhibitory Purkinje or $L_{\mathrm{sm}}$ afferents suppress the opposing channel—bounding motor outputs cleanly in $[0, 1]$ without negative runaway or dead-synapse ratcheting.
- **Sparse impact motor error & replacing eligibility traces (closed-loop Pong):** Without per-step action labels, the motor pathway updates replacing eligibility traces on every forward step ($\gamma_{\mathrm{elig}} = 0.92$):
  $$
  z_{\ell}[t] = \max\bigl(\gamma_{\mathrm{elig}}\, z_{\ell}[t-1],\; y_{\ell}[t]\bigr),
  \qquad \ell \in \{\mathrm{V1}_3, L_{\mathrm{sm}}, L_{\mathrm{motor}}\}.
  $$
  When the ball reaches the paddle row, with signed lateral offset $e_{\mathrm{imp}} = x_{\mathrm{ball}} - x_{\mathrm{paddle}}$, $\hat{e} = \mathrm{clip}(e_{\mathrm{imp}} / 2.5,\; -1,\; 1)$, and $s_{\mathrm{step}} = \min\bigl(4.0,\; \sqrt{\max(1, \Delta t_{\mathrm{imp}})}\bigr)$, the terminal motor error delivered to $L_{\mathrm{motor}} = [\texttt{Left}, \texttt{Right}]$ is
  $$
  e_{\mathrm{motor}} =
  \begin{cases}
  [-\hat{e},\; +\hat{e}] \cdot s_{\mathrm{step}}, & \text{on miss}, \\
  [-\hat{e},\; +\hat{e}] \cdot 0.25\,s_{\mathrm{step}}, & \text{on hit},
  \end{cases}
  $$
  propagated backward through $L_{\mathrm{motor}} \to L_{\mathrm{sm}}$ using the accumulated replacing traces $z_\ell$ (softly halved on hits, reset on misses).

### Conceptual system flow

![conceptual flow](paper/figures/architecture_cerebellar.png)

---

## 8. Biological Inspiration & Non-Equivalences

### Explicit hypotheses

- **Weight $w\_{ij}$ ↔ AMPA / $\mathrm{GABA}\_A$ ligand-gated synaptic conductance** [[15](#references), [21](#references)].
- **Dendritic bias $b\_{ij}$ ↔ local dendritic excitability threshold (excitatory only)** [[22](#references), [23](#references), [24](#references)]: models the effective AMPA drive required to overcome local dendritic leak and A-type $\mathrm{K}^+$ ($I_A$ / Kv4.2) shunting so local branch voltage crosses both the forward dendritic-spike threshold and the NMDA $\mathrm{Mg}^{2+}$-unblock threshold for plasticity eligibility. $\mathrm{GABA}_A$ inhibitory synapses lock $b_{ij} \equiv 0$.
- **Fixed proportional correction ($K_P$) + elastic pullback ($I\_{ij}$) consolidation ↔ fast glutamatergic teaching activation + Synaptic Tagging & Capture:** Early-phase corrections move synapses immediately while leaving a labile tag $I_{ij}$ that passively relaxes on re-activation unless captured by phasic dopamine on positive motor outcomes [[4](#references), [5](#references), [6](#references)]. Using $k_{I,\mathrm{el}} = 0$ in densely supervised V1 while restricting elastic dopamine capture to delayed-reward motor pathways avoids spatial cross-talk across unrelated retinotopic locations—consistent with why biological V1 receives far sparser dopaminergic innervation than motor and prefrontal regions.
- **Active-only elastic trace $I\_{ij}$:** A minimal active-set memory mechanism enabling reversible short-term corrections without $O(|\mathcal{E}|)$ background decay sweeps across inactive synapses.
- **Neuron-owned $(F_j, S_j)$ ↔ BCM-like metaplasticity & AIS homeostatic plasticity** [[13](#references), [16](#references), [17](#references)].
- **Correction-persistence $p_j[t]$:** An engineering control hypothesis for separating steady drift from oscillation; no molecular equivalence is claimed.
- **Filtered derivative damping ($K_D$):** A **theorized control mechanism**—no direct molecular plasticity equivalence is claimed. While neocortical pyramidal neurons exhibit fractional temporal differentiation (phase-lead adaptation) in their firing dynamics [[25](#references)], applying $d_j[t] + K_D(d_j[t] - \bar{d}_j[t-1])$ directly to synaptic error signals is an architectural hypothesis introduced to brake overshoot while preserving transient error impulses.

### Important non-equivalences

- The model does not claim that cortex or cerebellum executes these tensor operations or literal signed integrals.
- Fixed Dale's-law signs and synchronous discrete-time delayed feedback on $L_0$ are modeling abstractions, not biophysical membrane models.
- **Single per-edge $b\_{ij}$ as an intentional architectural simplification:** Biologically, A-type $\mathrm{K}^+$ (Kv4.2) forward thresholding and NMDA $\mathrm{Mg}^{2+}$-unblock plasticity gating are distinct channels that are **monotonically co-regulated** (not strictly proportional) and operate at the level of a **dendritic branch / subunit** rather than per individual synapse [[22](#references), [23](#references)]. Because BILP is an autoregressive neural network architecture rather than true biophysical membrane simulator, collapsing both gates into one per-edge scalar $b_{ij}$ is a deliberate simplicity trade-off. Whether slow $\mathrm{H}_2\mathrm{S}$-mediated sulfhydration [[7](#references), [14](#references)] helps keep AMPA forward transmission and NMDA plasticity gating aligned in real synapses is an open biological question not tested here. We are assuming it is the case.
- Next-frame pixel prediction is a controlled dense teaching signal for studying local credit assignment [[1](#references), [2](#references), [11](#references)], not a claim about the biological objective of the cerebellum.

---

## 9. Repository Guide & Experiment Logs

- [`experiments/common/`](experiments/common/): Shared sparse layers (`SparseConnectionLayer`, `OpponentFeedbackLayer`, `TwoInputComparatorLayer`, WTA, spatial masks) and local plasticity / homeostasis primitives (`PICorrection`, `backout_sparse_layer`, `update_bcm_activity`, `update_correction_gains`, `apply_soft_weight_update_`).
- [`experiments/pong/`](experiments/pong/): `16×16` Pong environment, cortical–sensorimotor–cerebellar controller, online training, and playback.
- [`experiments/moving_dot/`](experiments/moving_dot/): Single-dot, multi-dot physics, cerebellar predictive hierarchy, and ConvLSTM baseline benchmarks.
- [`experiments/video/`](experiments/video/): Generic video prediction and readout utilities.
- [`tests/`](tests/): Deterministic unit and integration tests (`pytest`).
- **Experiment tracking, run commands & design history:**
  - [Paper 1 Ablation Suite & 5-Seed Benchmark](PAPER1_ABLATIONS.md)
  - [Pong V1 & Cerebellar Experiment Log](EXPERIMENT_PONG_V1_CEREBELLAR.md)
  - [Neuron & Plasticity Experiment Log (`moving_dot`)](EXPERIMENT_NEURON_PLASTICITY.md)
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
8. _(Removed — Alzheimer's / neuroprotection conjecture deferred.)_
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
21. Gerstner, W. et al. (2014). [Neuronal Dynamics: Section 3.1 Synapses](https://neuronaldynamics.epfl.ch/online/Ch3.S1.html).
22. Poirazi, P., Brannon, T. & Mel, B. W. (2003). [Pyramidal Neuron as Two-Layer Neural Network](<https://doi.org/10.1016/s0896-6273(03)00149-1>).
23. Losonczy, A., Makara, J. K. & Magee, J. C. (2008). [Compartmentalized dendritic plasticity and input feature storage in neurons](https://doi.org/10.1038/nature06725).
24. Hoffman, D. A. et al. (1997). [K+ channel regulation of signal propagation in dendrites of hippocampal pyramidal neurons](https://doi.org/10.1038/43119).
25. Lundstrom, B. N., Higgs, M. H., Spain, W. J. & Fairhall, A. L. (2008). [Fractional differentiation by neocortical pyramidal neurons](https://doi.org/10.1038/nn.2212).

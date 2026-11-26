# Backout Backprop

Backout Backprop is a computational hypothesis for how a biologically inspired
network could learn continuously from local mechanisms. It is a
different neural-network paradigm rather than an argument that
backpropagation should be discarded. The implementation asks whether sparse
prediction can be learned without automatic differentiation, a separate
feedback network, or backpropagation through time.

The current model predicts the next-frame residual and exposes side readouts
for task features. Learning uses recorded activity on the forward path and a
signed correction that travels through the same sparse graph.

This repository is research code. Its biological correspondences are explicit
hypotheses, not claims that the brain implements these equations.

## Research thesis and biological motivation

The project begins from a biological constraint rather than from a desire to
approximate backpropagation: a physical synapse can observe activity on its two
sides, retain local chemical state, and respond to broader modulatory signals,
but it cannot inspect an arbitrary global computation graph. Animals also learn
continuously without separating inference into a forward phase and a
derivative-based training phase. Three-factor plasticity and eligibility-trace
research show that local coincidence can interact with delayed neuromodulation
over useful timescales [[4](#references), [5](#references)].

The working hypothesis is that prediction can provide the dense teaching
signal needed to organize such a network. Predicting the next-frame residual is
not claimed to be the cerebellum's literal objective. It is a controlled way to
ask whether locally corrected connections can discover a predictive basis from
which a smaller task-sensitive pathway can read object count, appearance,
motion, and physical behavior. This follows the broad motivation of predictive
representation learning while testing a very different learning rule
[[1](#references), [2](#references), [11](#references)].

The names used in the code describe computational inspiration:

- **Cortical oriented V1 microcolumns & direct subtractive feedback.** Across local `5×5` sensory neighborhoods, `8–16` microcolumns per patch trim synapses along specific oriented line axes without weight sharing—capturing the local orientation filtering that inspired convolutional neural networks (Hubel & Wiesel simple cells; LeCun et al. [[18](#references)]) via sparse pyramidal wiring. Top-down cortical predictions directly **subtract/inhibit every neuron of the input signal** ($e_i = x_i - \hat{x}_i$, following Rao & Ballard predictive coding [[19](#references)]) instead of spawning an extra interleaved residual neuron.
- **Granule-like predictive expansion ($L_g$).** A large, sparse cerebellar granule population expands cortical V1 features, inhibited sensory residuals, and motor efference copy into high-dimensional coincidence states.
- **Golgi-like / basket-cell inhibition.** Fixed inhibitory interneurons participate inside the learned graph alongside connectivity-matched Purkinje basket-cell lateral WTA inhibition.
- **Purkinje MPC controller ($L_p$).** The Purkinje sheet ($L_p$) is **never** used to predict raw sensory pixels; it acts as a **Model Predictive Control (MPC) motor controller** reading broad parallel fibers from $L_g$ and driving downstream motor actuators [[12](#references)].
- **Cerebellar motor output ($L\_{\text{motor}}$).** Purkinje signals drive opponent agonist/antagonist arrow controllers (`[Left, Right]` torque on `16×16` Pong) trained online by climbing-fiber motor error via backout and PI bias memory.

The central engineering claim under test is therefore narrower than
“biological intelligence”: useful deep prediction may emerge from recorded
active paths, connection-local state, neuron-local activity regulation, and a
broad teaching signal, without automatic differentiation or a learned
feedback network.

### Synaptic-control hypothesis

The model deliberately separates several forms of connection state because
they represent different control timescales:

- Connection weight is the forward efficacy of a pathway. AMPA-receptor
  trafficking is the closest biological analogy, although the scalar model
  omits receptor kinetics and synapse morphology
  [[15](#references)].
- Connection bias is a local activation threshold. NMDA-dependent coincidence
  and dendritic excitability motivate a gate that records whether a pathway
  actually participated.
- The proportional correction is a fast signed teaching action. Phasic
  dopamine and reward-prediction error motivate a spatially broad signal that
  acts only where local eligibility exists [[6](#references)]. The mapping
  from dopamine to \(K_P\) is an original hypothesis, not an established
  equivalence.
- The integral trace is slow connection-local memory. Activity-dependent H2S
  signaling and protein persulfidation can facilitate NMDA-dependent
  plasticity [[7](#references), [14](#references)]. The project hypothesizes
  that accumulated maintenance and its withdrawal can play a control role
  analogous to a leaky integral. Evidence linking reduced H2S/persulfidation
  with Alzheimer pathology motivates the maintenance interpretation
  [[8](#references)]; it does not prove a signed neural \(K_I\).
- The neuron-owned sliding activity threshold is a BCM-inspired
  metaplasticity signal [[13](#references)]. NMDA-receptor state and subunit
  composition are possible biological substrates for a changing plasticity
  threshold. The implementation is only BCM-like because it modulates a local
  correction rule rather than reproducing the canonical BCM equation.
- Neuron-wide activity can coordinate excitatory synaptic scaling with
  intrinsic excitability through shared calcium-dependent signaling
  [[17](#references)]. AIS position and composition also change
  homeostatically with activity [[16](#references)]. These results motivate
  neuron-owned AIS regulation, but do not establish the model's exact
  multiplier or a mapping from firing activity to dendritic gain.
- Dendritic proportional gain instead follows correction persistence: repeated
  same-direction correction raises \(K_P\), while reversal lowers it. This is
  an engineering control hypothesis; no specific molecular equivalence is
  claimed.
- Calcium buffering, including calbindin dynamics in Purkinje cells, motivates
  the possibility of derivative-like damping [[9](#references)]. This remains
  a weak hypothesis because calcium follows membrane and spike dynamics, not
  the derivative of prediction error. The active model has no \(K_D\) term.

For an overactive neuron, the current BCM-like rule lowers its stored AIS
proportional gain; for an underactive neuron it raises that gain. Task
correction and current activation still gate every threshold update. The rule
regulates intrinsic plasticity rather than directly forcing activity and
imposes no fixed firing-rate target.

## Neuron & plasticity model

### Connection and neuron equations

Throughout these equations, \(j\) indexes the postsynaptic neuron and \(i\)
indexes one of neuron \(j\)'s incoming dendrites. Each dendrite is connected
to a source neuron and stores a weight \(w_{ij}\), bias \(b_{ij}\), and PI
integral \(I_{ij}\). Every target neuron stores two activity averages used by
BCM-like plasticity.

The connection contribution is

\[
q_{ij}=\operatorname{ReLU}(w_{ij}x_i-b_{ij}),
\]

where:

- \(x_i\) is the recorded output feeding incoming dendrite \(i\);
- \(w_{ij}\) is the learned strength of dendrite \(i\) on neuron \(j\);
- \(b_{ij}\) is that connection's learned activation threshold;
- \(q_{ij}\) is the nonnegative contribution sent over the connection.

The target neuron computes

\[
u_j=\sum_i s_iq_{ij},
\qquad
y_j=a_j\operatorname{ReLU}(u_j-\theta_j),
\]

where:

- \(s_i\) is the feeding source neuron's fixed outgoing sign: \(+1\) for an
  excitatory neuron and \(-1\) for an inhibitory neuron;
- \(u_j\) is target neuron \(j\)'s signed integrated dendritic drive;
- \(a_j\) is neuron \(j\)'s output weight;
- \(\theta_j\) is its AIS-like activation threshold;
- \(y_j\) is the nonnegative output of the whole target neuron.

There is no output clamp. Connection weights are bounded above by `1.0`;
connection biases are clamped at zero. AIS thresholds have a zero lower bound
but no upper bound. The current experiment keeps \(a_j=1\): the neuron weight
is explicit in the forward model but is not presently plastic. Disabling AIS
homeostasis fixes \(\theta_j=0\).

#### Fast/slow EMA firing-history homeostasis

Homeostasis regulates each neuron's excitability and plasticity gain by comparing its recent firing history against a slower historical target:

- Each neuron maintains a fast recent squared-output EMA \(F_j\) (gain \(\alpha = 10^{-3}\)) and a slow reference EMA \(S_j\) (gain \(\beta = 2 \times 10^{-5}\)), both initialized to the neuron's calibrated mean squared activity \(\mathbb{E}[y_j^2]\):
  \[
  F_j[t] = (1 - \alpha) F_j[t-1] + \alpha y_j[t]^2,
  \qquad
  S_j[t] = (1 - \beta) S_j[t-1] + \beta y_j[t]^2.
  \]
- The activity ratio \(\rho_j = \sqrt{\frac{F_j + \epsilon_A}{S_j + \epsilon_A}}\) measures whether recent firing exceeds (\(\rho_j > 1\)) or lags (\(\rho_j < 1\)) the slow target, adjusting both the neuron's stored proportional plasticity gain \(K_{P,\mathrm{AIS},j}\) and its synaptic gate thresholds \(b_{ij} \ge 0\):
  \[
  b_{ij}[t] \leftarrow \max\!\left(0,\; b_{ij}[t-1] + 0.1\, K_P\, \operatorname{clip}\!\left(\frac{\sqrt{F_j[t]} - \sqrt{S_j[t]}}{\max(\sqrt{S_j[t]},\, 10^{-3})},\; -1,\; 2\right)\right).
  \]
- When a neuron becomes overactive relative to its slow baseline (\(\sqrt{F_j} > \sqrt{S_j}\)), its thresholds \(b_{ij}\) rise to curb runaway excitation; when activity drops below baseline (\(\sqrt{F_j} < \sqrt{S_j}\)), \(b_{ij}\) relaxes downward while preserving all dendritic PI integral memory traces. When a layer uses a non-zero somatic AIS coincidence threshold \(\theta_j > 0\) (such as \(L_2\)), homeostasis drifts \(\theta_j\) instead of \(b_{ij}\) so dendritic coincidence sensitivity stays intact.

Frame residuals can be positive or negative, so each output pixel has a
positive and negative channel:

\[
\widehat{\Delta x}
=\widehat{\Delta x}^{+}-\widehat{\Delta x}^{-}.
\]

The predicted next frame is the current frame plus this residual.

## Local learning rule

### Output correction

For true velocity $L_0[t+1]$ and predicted velocity $\widehat{L_0}[t+1]$, the physical error is

\[
e=L_0[t+1]-\widehat{L_0}[t+1].
\]

The positive and negative output channels receive corrections \([e,-e]\).
Only connections active during the recorded prediction are eligible for an
update.

### Bias PI controller

Each connection owns one bounded integral trace:

\[
I_{ij}[t]
=\operatorname{clip}
\left(
\lambda I_{ij}[t-1]+c_{ij}[t],
-I_{\max},
I_{\max}
\right),
\]

where:

- \(t\) is the learning cycle;
- \(c_{ij}[t]\) is the signed correction assigned to incoming dendrite \(i\)
  on neuron \(j\);
- \(\lambda\) is the passive integral-decay factor;
- \(I_{\max}\) is the anti-windup limit.

The connection bias update is

\[
\Delta b_{ij}
=K_{P,b,j}c_{ij}+K_{I,b}I_{ij},
\qquad
b_{ij}\leftarrow\max(0,b_{ij}-\Delta b_{ij}),
\]

where:

- \(K_{P,b,j}\) is neuron \(j\)'s dendritic-bias proportional gain, shared by
  its incoming connections;
- \(K_{I,b}\) is the fixed connection-bias integral gain.

The proportional term reacts immediately. The integral term accumulates
persistent correction, decays during inactivity, and unwinds when correction
changes sign. The integral is per connection; \(K_I\) itself is not adaptive.

### Correction-persistence gain adaptation

Firing rate cannot say whether a task correction is persistent or oscillatory.
The multi-dot model therefore compares each current connection correction with
its existing integral trace before adding the current correction:

\[
p_j[t]
=

\frac{\sum_i c_{ij}[t]I_{ij}[t-1]}
{\sqrt{
\left(\sum_i c_{ij}[t]^2\right)
\left(\sum_i I_{ij}[t-1]^2\right)
}+\epsilon_P}.
\]

Here \(p_j\) is the cosine similarity between the current signed corrections
and their decayed histories over neuron \(j\)'s eligible incoming connections.
The value is near \(+1\) when correction keeps the same direction, near
\(-1\) when it reverses, and zero when there is no usable history.
\(\epsilon_P\) prevents division by zero.

The same persistence signal changes the two dendritic proportional gains:

\[
K_{P,b,j}[t]
=\operatorname{clip}\left(
K_{P,b,j}[t-1]+\gamma K_{P,b,0}p_j[t],
\nu_{\min}K_{P,b,0},
\nu_{\max}K_{P,b,0}
\right),
\]

\[
K_{P,w,j}[t]
=\operatorname{clip}\left(
K_{P,w,j}[t-1]+\gamma K_{P,w,0}p_j[t],
\nu_{\min}K_{P,w,0},
\nu_{\max}K_{P,w,0}
\right).
\]

In these equations, \(K_{P,b,0}\) and \(K_{P,w,0}\) are the initial bias and
weight gains; \(\gamma\) is the additive adaptation rate; and
\(\nu_{\min},\nu_{\max}\) are relative saturation bounds. The multi-dot
default uses \(\gamma=0.0003\) and bounds `0.25×–4×`. \(K_{I,b}\) remains fixed.
This is a correction-dynamics controller, not dendritic firing-rate
homeostasis.

### Neuron-shared BCM-like adaptation

Every target neuron tracks two activity timescales from its output \(y_j\):

\[
F_j[t]
=(1-\alpha)F_j[t-1]+\alpha y_j[t]^2,
\]

\[
S_j[t]
=(1-\beta)S_j[t-1]+\beta y_j[t]^2,
\]

where:

- \(F_j\) is the fast exponential moving average of recent squared neuron
  output;
- \(S_j\) is a slower EMA of the same squared neuron output;
- \(\alpha=0.001\) is the fast averaging gain;
- \(\beta\) is the slow averaging gain and the additive gain-adaptation rate.
  The current swept default is `0.00002`; it is an engineering parameter, not
  a biologically fixed constant.

Both windows observe \(y_j^2\) directly. Earlier experiments cascaded the
windows by making the slow EMA observe the fast EMA. The parallel form is
easier to interpret.

The activity ratio is

\[
\rho_j
=\sqrt{
\frac{F_j+\epsilon_A}
{S_j+\epsilon_A}
},
\]

where \(\epsilon_A\) is a small layer-relative floor that prevents division by
zero. The symbol \(\rho_j\) is used here to distinguish this activity ratio
from the pre-weight AIS activation \(r_j\).

The activity error is

\[
h_j=1-\rho_j.
\]

An overactive neuron has \(\rho_j>1\) and therefore \(h_j<0\); an underactive
neuron has \(h_j>0\). The additive correction updates the neuron-owned AIS
proportional gain:

\[
K_{P,\mathrm{AIS},j}[t]
=\operatorname{clip}\left(
K_{P,\mathrm{AIS},j}[t-1]+\beta K_{P,b}h_j,
\mu_{\min}K_{P,b},
\mu_{\max}K_{P,b}
\right),
\]

Here \(K_{P,b}\) supplies the initial AIS-gain scale, \(\mu_{\min}\) and
\(\mu_{\max}\) are its relative floor and ceiling, and \(\beta\) is reused
from the slow activity window rather than adding another controller rate.
Each dendritic connection retains its own correction, eligibility, weight,
bias, and PI integral. The neuron-shared dendritic proportional gains, when
enabled, are controlled separately by correction persistence.

This is BCM-like rather than canonical BCM. The original
Bienenstock-Cooper-Munro rule combines instantaneous pre- and postsynaptic
activity with a slowly varying postsynaptic activity average. This
implementation similarly owns the sliding activity state at the postsynaptic
neuron, but uses its ratio to modulate the project's local correction rule
rather than the original BCM synaptic evolution equation.

### Weight correction

For an eligible active connection, the requested update is

\[
\Delta w_{ij}^{\mathrm{request}}
=\underbrace{K_{P,w,j}}_{\eta_{w,j}}s_i c_j x_i,
\]

where:

- \(K_{P,w,j}\), named the neuron dendritic weight gain in the implementation,
  is the proportional weight-correction gain shared by neuron \(j\)'s incoming
  connections;
- \(s_i\) is the source neuron's fixed outgoing sign;
- \(c_j\) is the correction requested at target neuron \(j\);
- \(x_i\) is the exact source activation recorded during the forward pass.

Potentiation and depression are symmetrically soft-bounded: depression is
multiplicative toward the positive floor ($w \exp(u / w)$), and potentiation is
multiplicative toward the upper ceiling
($w_{\max} - (w_{\max} - w)\exp(-u / (w_{\max} - w))$ with $w_{\max} = 1.0$),
so connections approach either bound smoothly without crossing sign, dying
irreversibly, or ratcheting upward under zero-mean noise. A saturated outward
update is discarded, and only the weight change actually applied is available to
deeper credit propagation.

### Credit propagation through depth

The final hidden layer receives a correction formed from the output error and
the recorded contributions of its active outgoing edges. Earlier hidden
layers use plasticity replay: the local weight change requested by the next
layer is converted into a desired source-signal change and averaged across
eligible outgoing edges.

This is a local credit-assignment heuristic. It is not the gradient:

- no derivative chain is evaluated;
- no backward forward-pass with inverted weights is run;
- conflicting downstream requests are averaged;
- an inactive edge receives no update;
- a source with no eligible outgoing edge receives no correction.

Forward and correction work are linear in the number of physically present
edges, apart from evaluation and task-slot assignment.

## BCM state ownership

BCM activity state belongs to the postsynaptic neuron, while learned efficacy,
threshold, eligibility, and PI memory remain connection-specific. This is
still a local rule: every incoming dendrite can respond to the same
postsynaptic voltage/calcium environment without sharing its own synaptic
state with neighboring connections.

This ownership also gives the neuron one aggregate homeostatic signal and
requires two activity values per neuron rather than two values per connection.

## System architectures

### Spatial and temporal organization

Hidden layers preserve two-dimensional Cartesian topology. In the multi-dot
benchmark, the hidden maps contract linearly from a configured peak side
length to the 16×16 output side. For example, depth three and peak side 42 use
hidden sides `42 → 29 → 16`.

An optional cerebellar-style skip topology connects every granule map directly
to the predictive output. In a two-layer model, the second map still receives
the first map sequentially, while the output receives their concatenation.
Output correction is split back across both direct source ranges; the first
map also receives correction replayed through the second map. When both
requests exist they are averaged. The Purkinje-like side readout already taps
every depth, so this option changes the predictive path rather than merely
adding another diagnostic tap.

Connections are sampled with two-dimensional Gaussian locality. Cartesian
models apply locality to input, hidden, and output projections; a
hidden-only locality scope would break the spatial interpretation.

The first hidden layer (Layer 0) replaces an explicit temporal-difference
operator with a discrete-time opponent inhibitory feedback loop. Each spatial
column \(k \in \{0, \dots, N_0 - 1\}\) contains an interleaved neuron pair: an
ON-transient neuron at even index \(j = 2k\) and an OFF-transient neuron at odd
index \(j = 2k + 1\). Layer 0 receives the current sensory frame
\(x[t] \in \mathbb{R}_{\ge 0}^{N_{\mathrm{in}}}\) concatenated with a one-step
delayed column feedback state \(f[t-1] \in \mathbb{R}_{\ge 0}^{N_0}\):

\[
\tilde{x}[t] = \begin{bmatrix} x[t] \\ f[t-1] \end{bmatrix},
\qquad
q_{ij}[t] = \operatorname{ReLU}\!\left(w_{ij}\tilde{x}_i[t] - b_{ij}\right).
\]

Sensory and delayed feedback connections enter the paired column neurons with
opponent signs:

- **Sensory inputs** (\(i < N_{\mathrm{in}}\)) excite the ON neuron
  (\(s_{i,2k} = +1\)) and inhibit the OFF neuron (\(s_{i,2k+1} = -1\)) across a
  shared local Gaussian receptive field \(\mathcal{E}_{\mathrm{sens}}(k)\).
- **Column-local delayed feedback** (\(i = N_{\mathrm{in}} + k\)) inhibits the
  ON neuron (\(s_{N_{\mathrm{in}}+k,\,2k} = -1\)) and excites the OFF neuron
  (\(s_{N_{\mathrm{in}}+k,\,2k+1} = +1\)).

The integrated drives and post-AIS outputs for column \(k\) are therefore

\[
u_{2k}[t]
= \sum_{i \in \mathcal{E}_{\mathrm{sens}}(2k)} q_{i,2k}[t]

- q_{N_{\mathrm{in}}+k,\,2k}[t],
  \qquad
  y_{2k}[t]
  = a_{2k}\operatorname{ReLU}\!\left(u_{2k}[t] - \theta_{2k}\right),
  \]

\[
u_{2k+1}[t]
= q_{N_{\mathrm{in}}+k,\,2k+1}[t]

- \sum_{i \in \mathcal{E}_{\mathrm{sens}}(2k+1)} q_{i,2k+1}[t],
  \qquad
  y_{2k+1}[t]
  = a_{2k+1}\operatorname{ReLU}\!\left(u_{2k+1}[t] - \theta_{2k+1}\right).
  \]

To prevent period-2 oscillation across multi-frame trajectories when a stimulus
remains within a column's receptive field, the delayed feedback state \(f_k[t]\)
is driven by the column's uninhibited sensory activation normalized by its
initial calibrated feedback weight \(\bar{w}_{\mathrm{fb},k}\):

\[
g_k[t]
= a_{2k}\operatorname{ReLU}\!\left(
\sum_{i \in \mathcal{E}_{\mathrm{sens}}(2k)} q_{i,2k}[t] - \theta_{2k}
\right),
\qquad
f_k[t] = \frac{g_k[t]}{\bar{w}_{\mathrm{fb},k}},
\qquad
\bar{w}_{\mathrm{fb},k}
= \frac{1}{2}\left(
w_{N_{\mathrm{in}}+k,\,2k}[0] + w_{N_{\mathrm{in}}+k,\,2k+1}[0]
\right).
\]

Every sensory and feedback synapse on Layer 0 learns through the exact same
local plasticity rule as all other layers, without an inverse
temporal-difference target rule. Ordinary later hidden layers remain stateless
between frames.

### Cortical predictive subtraction & cerebellar MPC control

Following Rao & Ballard predictive coding [[19](#references)] and the local receptive-field organization that originally inspired CNNs (LeCun et al. [[18](#references)], generalized here without sliding weight sharing), the active architecture in [`experiments/pong/network.py`](experiments/pong/network.py) separates **cortical sensory prediction** from **cerebellar MPC motor control**:

1. **Direct Input Subtraction (No Interleaved Residual Neuron)**: Top-down prediction $\hat{x}[t]$ from cortical `V1` directly inhibits/subtracts every neuron of the input signal ($e[t] = x[t] - \hat{x}[t]$) rather than appending a separate interleaved ON/OFF layer. Non-vanishing $L_0$ motion transients and unexpected onset $\operatorname{ReLU}(e[t])$ excite `V1`, while over-prediction $\operatorname{ReLU}(-e[t])$ suppresses stale `V1` expectations.
2. **Unshared Oriented-Line `V1_1` Microcolumns, Local `V1_2`, and 1-to-1 Sensorimotor `V1_3`**: Over each `5×5` patch of the `16×16` grid, `8–16` pyramidal microcolumns (`build_v1_line_mask`) retain synapses strictly along a 1-pixel-wide oriented line at angle $\theta_c = \pi c / C$, owning independent weights per spatial location (single CNN-like local feature layer). The second cortical layer `V1_2` (`16×16×8`) integrates pure local `V1_1` orientations with fan-in-normalized homeostasis (`h_gain = 1 / mean_fan_in`). A lightweight 1-to-1 sensorimotor correction layer `V1_3` (`K = 3` per neuron: `V1_2[j]` + fully connected zero-order-hold `L_motor[t-1]`) modulates each cortical feature with motor efference before projecting to `v1_pred` (predicting the full 16×16 paired ON/OFF velocity residual, including the paddle row) and cerebellar granule expansion `Lg`.
3. **Closed-Loop Cerebellar MPC Controller ($L_g \to L_p \to L\_{\text{motor}} \xrightarrow{\text{ZOH}} V1\_2, L_g$) & Biological TD-Dopamine ($L_g \to [V^+, V^-]$)**: Granule expansion $L_g$ combines `V1_2` cortical states, `V1`'s 1-step-ahead residual prediction, visual transients (including the bottom paddle row), and zero-order-hold motor efference `L_motor[t-1]` (with optional ZOH recurrent `Lg[t-1] → Lg[t]` via `--recurrent-granule`); broad parallel fibers feed the 100% inhibitory (GABAergic) Purkinje 2D sheet $L_p$ (with connectivity-matched basket-cell WTA); and $L_p$ sculpts tonically active opponent `[Left, Right]` Deep Cerebellar Nuclei (`L_motor`, negative AIS threshold $\theta_{\text{DCN}} = -1.0$ so zero Purkinje input yields tonic `[1, 1]` requiring Purkinje inhibition and disinhibitory pauses to steer). `L_motor[t-1] → V1_2` acts as a zero-order-hold efference copy so `V1_2` learns to predict both ball and paddle motion from its own incoming weights, without cortical or granule feedback corrupting cerebellar motor error. Instead of any hardcoded visual-intercept parser or task-specific action logic, a paired non-negative value readout $L_g \to [V^+, V^-]$ ($V[t] = V^+[t] - V^-[t]$) learns expected hit/miss value via TD($\lambda$) ($\delta_{\text{TD}}[t] = r[t] + \gamma V[t] - V[t-1]$ with `0.90` replacing eligibility traces and silent-step aggregation `min(6, sqrt(steps_since_reward))` on real outcomes), driving task-agnostic centered motor credit `(motor_out - mean(motor_out))` on `L_motor → Lp → Lg` and 3-state continuous eligibility-gated dopamine (positive lock-in / neutral / negative rollback) on real reward events.

```
Sensory Frame x[t] ──▶ (+)◀──(-)── v1_pred(V1_2[t-1])       [Direct subtraction on full 16×16 frame]
                        │
                        ▼  L0 motion Δx[t] + e[t] = x[t] - x̂[t]
                V1_1 Oriented Microcolumns (unshared 5×5 lines, 8 channels, CNN-like)
                        │
                        ▼  (local 2D pure visual integration)
                      V1_2 (Local 16×16×8, fan-in-normalized homeostasis)
                        │
                        ▼  1-to-1 V1_2[j]  ◀── ZOH L_motor[t-1] (K=3 sensorimotor correction)
                      V1_3 (2048, motor-modulated cortical representation)
                        │
                        ├──▶ v1_pred (local) ──▶ next-frame residual Δx̂[t+1|t] & top-down x̂[t]
                        │
                        ▼  (+ Δx̂⁺[t+1|t] + visual/paddle row 15 + ZOH L_motor[t-1])
                Lg (Cerebellar Granule Expansion, coincidence-gated, predicts V1_2)
                        │
                        ├──▶ lg_value [V+, V-] ──▶ expected hit/miss value V[t] = V⁺[t] - V⁻[t] (TD-dopamine)
                        │
                        ▼  (broad parallel fibers)
                Lp (100% Inhibitory GABAergic Purkinje 2D Sheet, Basket-Cell WTA)
                        │  (inhibitory synapses, lp_output_sign = -1)
                        ▼
                L_motor / DCN [Left, Right] (Tonic baseline θ = -1.0 → [1, 1] at zero Lp; steered by disinhibition)
```

_(An earlier transitional moving-dot visual predictor that attached `l2_vel_head` and visual prediction `Lout` to $L_p$ is preserved in [`experiments/moving_dot/cerebellar_network.py`](experiments/moving_dot/cerebellar_network.py) for comparison.)_

### Credit percolation and learning dynamics

1. **Two-Stage Self-Supervised Error Percolation**: Learned predictive connections update via NLMS-normalized causal plasticity replay with signed excitatory/inhibitory outgoing weights while calibrated $L_0, L_1$ sensory front-ends remain fixed:
   - Using opponent signed ON/OFF velocity error $\operatorname{opp}(L_0[t+1] - \widehat{L_0})$ per pixel pair, $L_{2 \to 0}$ updates from the baseline prediction error ($L_0[t+1] - \widehat{L_0}_{\text{base}}[t+1]$) and percolates $\delta L_{2,\text{head}}$ back to $L_2$.
   - The cerebellar loop $L_{\text{out}} \to L_p \to L_g \to L_2$ updates from the total prediction error ($L_0[t+1] - \widehat{L_0}[t+1]$) with `learning_rate_scale=0.5` on $L_{\text{out}}$, combining at $L_g$ with `0.2 * delta_lg_from_l2_pred` from $L_{g \to 2}$ and combining at $L_2$ as $\delta L_2 = \delta L_{2,\text{head}} + 0.2\,\delta L_{2,g}$.
2. **Fast/Slow EMA Firing-History Homeostasis**: Each neuron in $L_2, L_g, L_p$ tracks a fast recent squared-activity EMA ($F_j$, gain $10^{-3}$ on $L_2, L_g$ and $10^{-2}$ on $L_p$ to avoid lag-induced threshold overshoot) against a slow historical target EMA ($S_j$, gain $2 \times 10^{-5}$) initialized during calibration. Deviations between $\sqrt{F_j}$ and $\sqrt{S_j}$ smoothly regulate somatic AIS threshold $\theta_j$ on $L_2$ and dendritic gate thresholds $b_{ij}$ on $L_g, L_p$ (with symmetric relative-error clamping $[-1, 1]$ on $L_p$ and target activity $0.15$) without resetting PI integral memory traces.
3. **Open-Loop Calibration**: Initial active fan-in normalization, somatic coincidence thresholding on $L_2$, and quiet output initialization ($0.25\times$ scaling on `l2_vel_head`, `lg_pred`, and `Lout`) are performed with feedback held at zero ($L_p[-1] = 0.0$), preventing recurrent loop amplification before weights are bounded.
4. **Sensory Frame Gain Metrics**: Predictive improvement is evaluated in image-frame space against persistence ($x[t]$) using both RMSE and MSE reductions alongside peak dot position accuracy (`Pos Acc %`):
   $$\text{Gain}_{\text{RMS}} = \left(1 - \frac{\text{RMSE}(\widehat{x}[t+1], x[t+1])}{\text{RMSE}(x[t], x[t+1])}\right) \times 100\%, \qquad \text{Gain}_{\text{MSE}} = \left(1 - \frac{\text{MSE}(\widehat{x}[t+1], x[t+1])}{\text{MSE}(x[t], x[t+1])}\right) \times 100\%.$$

## Biological interpretation

### Established biological facts used as inspiration

- Synaptic efficacy can change locally and depends on presynaptic activity,
  postsynaptic state, and neuromodulatory signals.
- AMPA-receptor trafficking contributes to changes in excitatory synaptic
  efficacy.
- NMDA receptors participate in coincidence detection and plasticity
  induction; receptor composition, including GluN2 subunits, affects
  plasticity thresholds and timescales.
- Dopamine can carry reward-prediction information and modulate
  NMDA-dependent plasticity.
- Activity-dependent H2S signaling and protein persulfidation can facilitate
  NMDA-dependent plasticity. H2S and polysulfides also modulate NMDA receptors
  and neurotransmitter release in learning and memory.
- Calcium buffers such as calbindin shape calcium-transient amplitude and
  timing.

These facts motivate local state and multiple timescales. They do not establish
the mathematical correspondences below.

### Explicit hypotheses in this project

- **Connection weight \(w\_{ij}\) ↔ synaptic efficacy.** AMPAR-mediated
  efficacy is the closest interpretation of the forward weight.
- **Connection bias \(b\_{ij}\) ↔ dendritic activation threshold.** It
  represents whether a source signal is strong enough to contribute, not a
  literal receptor voltage.
- **Fast signed correction ↔ dopamine-like teaching modulation.** Dopamine is
  spatially broad and is not literally \(K_P\) or a universal scalar error.
  The analogy is that a broad teaching signal acts only where a local
  eligibility state exists.
- **Fast/slow activity averages ↔ BCM-like metaplasticity.** A possible
  substrate is activity-dependent NMDA-receptor state or subunit composition.
  Finite receptor availability is qualitatively consistent with bounded
  AIS plasticity gain, but the numerical `0.25×–4×` limits are engineering
  choices.
- **PI integral ↔ slow H2S/persulfidation maintenance.** The hypothesis is
  that repeated eligible activity accumulates a slower state and withdrawal
  lets it decay. The evidence supports a role in plasticity and maintenance,
  not a signed mathematical integral.
- **Calcium buffering ↔ derivative-like damping.** This is the weakest
  analogy. Calcium dynamics respond to voltage and spikes, not directly to the
  derivative of prediction error. No \(K_D\) term is currently implemented.

### Important non-equivalences

- The model does not claim that cortex or cerebellum performs these tensor
  operations.
- Purkinje-like taps are computational side readouts, not anatomical Purkinje
  cells.
- Fixed inhibitory signs are a modeling abstraction, not a complete account
  of Golgi, basket, stellate, or deep cerebellar circuitry.
- The discrete-time delayed feedback state on Layer 0 is a synchronous
  modeling abstraction for local inhibitory/excitatory temporal opponency, not
  a continuous-time biophysical membrane model.
- Pixel prediction is used to train a predictive basis; it is not asserted to
  be the biological objective of the cerebellum.

## Empirical findings and ablation summary

The central mechanisms of Backout Backprop have undergone extensive ablation testing across shallow and deep benchmarks. Detailed chronological campaign notes, numerical logs, and design progressions are maintained in the [Research Journal](JOURNAL.md), with unsuccessful mechanisms documented in [Unsuccessful experiments](UNSUCCESSFUL_EXPERIMENTS.md) and viable dormant ideas in [Alternative designs](ALTERNATIVE_DESIGNS.md).

Key empirical conclusions include:

1. **Hidden local correction is functional**: On controlled motion benchmarks, the full learner reaches high predictive accuracy while freezing hidden weights and biases reduces accuracy to near-zero (`0.08%`), proving that hidden layers discover a genuinely predictive basis rather than merely presenting fixed random features.
2. **Integral memory ($K_I$) removes persistent threshold error**: PI connection controllers consistently outperform proportional-only updates across matched ablations (e.g. `46.7%` vs `33.2%` in residual-state tests, and `93.6%` vs `89.4%` in pruning tests), confirming the necessity of a connection-local leaky memory trace.
3. **Discrete-time opponent feedback replaces hand-coded differences**: Replacing hardcoded temporal-difference operators with discrete-time opponent inhibitory feedback loops ($L_0$) matches the hand-coded performance within sampling noise (`74.2%` vs `74.5%`), demonstrating that temporal opponency can be learned and balanced through ordinary local plasticity.
4. **Correction-gated AIS homeostasis stabilizes depth**: Shared postsynaptic activity regulation on axon initial segment (AIS) thresholds prevents deep networks from falling into saturation or silence, dramatically closing the performance gap between shallow and multi-layer networks.
5. **Spatial locality is an essential inductive bias**: Preserving 2D Cartesian spatial geometry across input, hidden, and output projections is critical for feature specialization; index-only or non-spatial wiring harms generalization.
6. **Self-supervision decouples task from representation**: Rather than relying on external supervised labels to force feature discovery, a closed-loop forward model that predicts future sensory dynamics ($L_{out} \to L_0$) allows velocity and acceleration representations to emerge organically.

## Benchmarks

### Multi-dot physics

The main intermediate task uses two to six dots on a 16×16 grayscale canvas.
Dots have different intensities. At least one dot reflects from boundaries and
one wraps through them. Dots pass through one another; overlapping dots render
the brighter value without changing either trajectory.

Two scores must remain separate:

- **Granule score:** one-step MSE reduction relative to persistence.
- **Purkinje accuracy:** one minus group-weighted, permutation-matched feature
  error.

Purkinje gain, autoregressive rollout gain, count accuracy, velocity accuracy,
physics accuracy, hidden activity, edge activity, and throughput are reported
separately. A high feature score does not imply accurate next-frame prediction.

The current neuron-shared BCM result at depth three, peak side 42, seed 3, and
50,000 observations is:

- granule gain: `29.7%`;
- rollout gain: `31.2%`;
- Purkinje accuracy: `81.0%`;
- count accuracy: `62.5%`;
- velocity accuracy: `0.0%`;
- physics accuracy: `96.7%`.

Velocity remains unsolved. The readout can classify static or shortcut
features while the predictive trunk still fails to estimate motion accurately.

Run the benchmark with:

```bash
python -m experiments.moving_dot.multi_dot_embedding \
  --hidden-layers=3 \
  --hidden-size=42
```

Run the supervised ConvLSTM task baseline with:

```bash
python -m experiments.moving_dot.convlstm_baseline
```

The ConvLSTM is a downstream-task baseline, not a matched learning-rule
ablation. Convolutional weight sharing and backpropagation give it different
inductive bias and computation.

### Cerebellar predictive network

The modular cerebellar predictive hierarchy ([`experiments/moving_dot/cerebellar_network.py`](experiments/moving_dot/cerebellar_network.py)) evaluates self-supervised predictive tracking on single-dot and multi-dot scenes using 2D Gaussian retinotopic wiring, fixed inhibitory interneurons, open-loop fan-in normalization, and fast/slow EMA firing-history homeostasis.

#### 1. Running online training and saving model weights

The runner ([`experiments/moving_dot/cerebellar_sweep.py`](experiments/moving_dot/cerebellar_sweep.py)) trains online from streamed trajectories, monitors progress against held-out validation scenes, and automatically saves the trained model weights:

```bash
# Single moving dot using default two-stage coincidence configuration (5x5 grid, 10000 steps)
python -m experiments.moving_dot.cerebellar_sweep

# Explicit sparse 2D retinotopic configuration (6x6 grid)
python -m experiments.moving_dot.cerebellar_sweep \
  --grid-size=6 \
  --dots=1 \
  --observations=10000 \
  --eval-interval=1000 \
  --embedding-side=16 \
  --granule-side=40 \
  --purkinje-side=16 \
  --connectivity-ratio=0.06 \
  --granule-connectivity=0.04 \
  --embedding-connectivity=0.10 \
  --locality-sigma=0.40 \
  --inhibitory-fraction=0.06 \
  --lr=0.05 \
  --save-weights=artifacts/cerebellar_model.pt

# Two moving dots (5x5 or 6x6 grid, multi-dot scene)
python -m experiments.moving_dot.cerebellar_sweep \
  --grid-size=6 \
  --dots=2 \
  --observations=10000 \
  --eval-interval=1000 \
  --embedding-side=16 \
  --granule-side=40 \
  --purkinje-side=16 \
  --connectivity-ratio=0.06 \
  --granule-connectivity=0.04 \
  --embedding-connectivity=0.10 \
  --locality-sigma=0.40 \
  --inhibitory-fraction=0.06 \
  --lr=0.05 \
  --save-weights=artifacts/cerebellar_model_2dots.pt
```

Key CLI options for `cerebellar_sweep`:

- `--grid-size`: Canvas side length (default: `5`, e.g. `6` for 6×6).
- `--dots`: Number of concurrently moving dots in scene (default: `1`).
- `--observations`: Total online streaming observation steps (default: `10000`).
- `--eval-interval`: Interval between evaluations on held-out scenes (default: `1000`).
- `--embedding-side`: 2D side length for coincidence-gated embedding sheet $L_2$ (default: `16` $\to$ 256 units).
- `--granule-side`: 2D side length for granule expansion sheet $L_g$ (default: `40` $\to$ 1600 units).
- `--purkinje-side`: 2D side length for Purkinje sheet $L_p$ translated by $L_{\text{out}}$ into $L_0$ (default: `16` $\to$ 256 units).
- `--connectivity-ratio`: Base retinotopic connectivity fraction (default: `0.06`).
- `--granule-connectivity`: Connectivity ratio override for $L_g$ parallel fibers (default: `0.04`).
- `--embedding-connectivity`: Connectivity ratio override for $L_2$ embedding connections (default: `0.10`).
- `--locality-sigma`: Gaussian 2D retinotopic locality width $\sigma$ (default: `0.40`).
- `--inhibitory-fraction`: Fraction of fixed inhibitory neurons in $L_2, L_g, L_p$ (default: `0.06`).
- `--kp` / `--ki`: Proportional and integral gains for dendritic bias PI controllers (default: `1.5e-3` / `1.5e-4`).
- `--lr` (or `--learning-rate`): Synaptic weight learning rate $\eta_w$ (default: `0.05`).
- `--save-weights`: Path to save serialized model weights `.pt` file (default: `artifacts/cerebellar_model.pt`).
- `--output-csv` / `--output-json`: Optional export paths for trial summaries and full step logs.

#### 2. Generating 8-panel diagnostic visual animations (GIF)

To render real-time tracking showing camera frames, model predictions, prediction error heatmaps, physical sensory motion deltas, and internal $L_2, L_g, L_p$ retinotopic sheets ([`experiments/moving_dot/cerebellar_visualization.py`](experiments/moving_dot/cerebellar_visualization.py)), the script loads the pre-trained weights directly **without retraining**:

```bash
# Render 25-frame GIF for a single moving dot from saved weights
python -m experiments.moving_dot.cerebellar_visualization \
  --weights=artifacts/cerebellar_model.pt \
  --dots=1 \
  --output-gif=artifacts/cerebellar_prediction.gif

# Render 25-frame GIF for two moving dots from saved weights
python -m experiments.moving_dot.cerebellar_visualization \
  --weights=artifacts/cerebellar_model_2dots.pt \
  --dots=2 \
  --output-gif=artifacts/cerebellar_prediction_2dots.gif
```

Key CLI options for `cerebellar_visualization`:

- `--weights`: Path to saved model weights `.pt` file generated by `cerebellar_sweep` (default: `artifacts/cerebellar_model.pt`). Loads instantly without retraining.
- `--dots`: Number of moving dots in test scene (`1` or `2`, default: `1`).
- `--trajectory-length`: Number of animation frames in test trajectory (default: `25`).
- `--duration`: Milliseconds per frame in output animation (default: `350` ms).
- `--output-gif`: Output GIF destination path (default: `artifacts/cerebellar_prediction.gif`).
- `--save-frames-dir`: Optional directory to save individual PNG frames.

#### 3. Running unit and integration tests

Run the dedicated test suite for the cerebellar network:

```bash
pytest tests/test_cerebellar_network.py -v
```

Or run the full repository test suite:

```bash
pytest
```

### Cerebellar motor control on 16×16 Pong (`experiments/pong/`)

Because biological cerebellum drives **motor control** rather than visual pixel prediction, and biological V1 extracts local **oriented lines** without weight sharing while predictive feedback directly **inhibits each input neuron**, [`experiments/pong/`](experiments/pong/network.py) implements a three-part cortical–cerebellar motor controller on a self-contained [`Pong16x16`](experiments/pong/env.py) environment:

1. **Direct Per-Neuron Subtractive Feedback**: Top-down V1 prediction (`v1_pred`) directly subtracts/inhibits each of the `256` sensory input neurons ($e_i[t] = x_i[t] - \hat{x}_i[t]$) rather than creating redundant interleaved ON/OFF residual neurons.
2. **Unshared Oriented V1 Microcolumns (`build_v1_line_mask`)**: Across local `5×5` patches over the `16×16` grid, `8–16` microcolumns per center trim their synapses to 1-pixel-wide oriented lines without weight sharing.
3. **Cerebellar Left/Right Motor Loop (`Lg -> Lp -> L_motor`)**: Granule coincidence expansion `Lg` (`32×32`) and Purkinje sheet `Lp` (`16×16`, connectivity-matched basket-cell WTA) output opponent `[Left, Right]` arrow drives trained online via climbing-fiber lateral error backout (no autograd).

Run online Pong training, evaluation, weight saving, and playback/GIF rendering (`12,000` steps reaches **`+38.6%`** dynamic interior MSE gain at `--max-speed=1` [`57.1%` hit rate, `65.9%` action match] and **`+36.9%`** at variable `--max-speed=2` [`82.0%` wall suppression, `58.2%` final / `65.3%` peak action match]):

```bash
# Train and save speed-1 and variable-speed (max-speed=2) checkpoints
python -m experiments.pong.train_pong --observations=12000 --eval-interval=2000 --max-speed=1 --save-weights=artifacts/pong_model.pt
python -m experiments.pong.train_pong --observations=12000 --eval-interval=2000 --max-speed=2 --save-weights=artifacts/pong_model_speed2.pt --save-gif=artifacts/pong_speed2.gif

# Play Pong directly from saved weights (no retraining)
python -m experiments.pong.play_pong --weights=artifacts/pong_model.pt --max-speed=1 --episodes=20 --steps=100
python -m experiments.pong.play_pong --weights=artifacts/pong_model_speed2.pt --max-speed=2 --episodes=20 --steps=100 --render-ascii

pytest tests/test_pong_cerebellar.py -v
```

### Physion

Physion experiments apply the same predictive trunk to controlled physical
scenes and optionally train side embeddings from simulator state. Simulator
metadata is a training target, never a predictive-trunk input.

Relevant entry points are:

```bash
python -m experiments.video.physion_contact
python -m experiments.video.physion_embedding
```

Physion contact and embedding results remain preliminary. Current runs do not
justify a claim of general physical understanding or successful contact
prediction.

## Pruning and initialization

Initialization uses unlabeled multi-frame calibration scenes to calibrate
connection biases, Layer 0 feedback balance, and active fan-in. Signed hidden
transitions additionally normalize expected excitatory and inhibitory
contribution.

Pruning is delayed until both frame prediction and feature extraction mature.
One maturity pass removes connections never observed active during the full
history. Pruning physically compacts edge topology, PI state, activity
counters, and initial-value diagnostics together. Neuron-owned BCM state
remains aligned with the unchanged target-neuron population.

Weight saturation prevents unbounded connection gain. It does not bound neuron
output, because many active connections can still sum to a large value.

## Scope and success criteria

The project has established that:

- hidden layers can learn from local active-path correction without autograd;
- plasticity replay remains finite through several layers;
- side-task correction can shape predictive hidden layers;
- connection saturation and anti-windup are necessary for stable long runs;
- a neuron-shared sliding activity threshold can stabilize connection-specific
  plasticity without storing activity windows on every edge.

It has not established that:

- the rule matches or approximates the gradient;
- the architecture learns velocity reliably;
- it beats conventional recurrent or convolutional models on sample
  efficiency;
- its biological hypotheses are correct;
- it is cheaper than backpropagation on GPU or NPU hardware;
- it generalizes from toy dots to unrestricted physical video.

The next success criterion is a multi-seed neuron-shared model that beats
persistence in one-step and rollout prediction while retaining stable
aggregate neuron activity and improving velocity readout.

## Repository guide

- `experiments/common/`: sparse connections and PI correction.
- `experiments/moving_dot/`: shallow, deep, multi-dot, cerebellar predictive hierarchy, and ConvLSTM benchmarks.
- `experiments/pong/`: `16×16` Pong environment, oriented-line V1 microcolumns, direct subtractive feedback, and cerebellar Left/Right motor control.
- `experiments/video/`: Physion and generic video experiments.
- `tests/`: deterministic unit and integration tests.
- [Architecture proposal](PROPOSAL_SKIP_L2_AND_NEURAL_TRANSFORMER.md): revised V1 line microcolumns, direct subtractive feedback, and Pong motor control design.
- [Model deep dives](MODEL_DEEP_DIVES.md): detailed sweeps and measurements.
- [Alternative designs](ALTERNATIVE_DESIGNS.md): viable designs not currently
  active.
- [Unsuccessful experiments](UNSUCCESSFUL_EXPERIMENTS.md): rejected or
  inconclusive experiments.

## References

1. LeCun, Y. (2022). [A Path Towards Autonomous Machine
   Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf).
2. Assran, M. et al. (2023). [Self-Supervised Learning from Images with a
   Joint-Embedding Predictive
   Architecture](https://arxiv.org/abs/2301.08243).
3. Lillicrap, T. P. et al. (2016). [Random Synaptic Feedback Weights Support
   Error Backpropagation for Deep
   Learning](https://www.nature.com/articles/ncomms13276).
4. Frémaux, N. & Gerstner, W. (2016). [Neuromodulated Spike-Timing-Dependent
   Plasticity, and Theory of Three-Factor Learning
   Rules](https://doi.org/10.3389/fncir.2015.00085).
5. Gerstner, W. et al. (2018). [Eligibility Traces and Plasticity on Behavioral
   Time Scales](https://doi.org/10.3389/fncir.2018.00053).
6. Pignatelli, M. & Bonci, A. (2015). [Role of Dopamine Neurons in Reward and
   Aversion](https://doi.org/10.1016/j.neuron.2015.04.015).
7. Li, S. et al. (2017). [Activity-Dependent Sulfhydration Signal Controls
   NMDA-Receptor-Dependent Synaptic
   Plasticity](https://doi.org/10.1089/ars.2016.6936).
8. Giovinazzo, D. et al. (2021). [Hydrogen Sulfide Is Neuroprotective in
   Alzheimer's Disease](https://doi.org/10.1073/pnas.2017225118).
9. Schmidt, H. (2012). [Three Functional Facets of Calbindin
   D-28k](https://pmc.ncbi.nlm.nih.gov/articles/PMC3304297/).
10. Bear, D. M. et al. (2021). [Physion: Evaluating Physical Prediction from
    Vision in Humans and
    Machines](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/d09bf41544a3365a46c9077ebb5e35c3-Abstract-round1.html).
11. Bardes, A. et al. (2024). [V-JEPA: Latent Video
    Prediction](https://openreview.net/forum?id=WFYbBOEOtv).
12. Apps, R. & Garwicz, M. (2005). [Anatomical and Physiological Foundations
    of Cerebellar Information
    Processing](https://doi.org/10.1038/nrn1646).
13. Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). [Theory for the
    Development of Neuron Selectivity: Orientation Specificity and Binocular
    Interaction in Visual
    Cortex](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982).
14. Munteanu, C. et al. (2025). [Hydrogen Sulfide
    (H2S- or H2Sn-Polysulfides) in Synaptic Plasticity: Modulation of NMDA
    Receptors and Neurotransmitter Release in Learning and
    Memory](https://doi.org/10.3390/ijms26073131).
15. Turrigiano, G. G. (2008). [The Self-Tuning Neuron: Synaptic Scaling of
    Excitatory Synapses](https://doi.org/10.1016/j.cell.2008.10.008).
16. Grubb, M. S. & Burrone, J. (2010). [Activity-Dependent Relocation of the
    Axon Initial Segment Fine-Tunes Neuronal
    Excitability](https://doi.org/10.1038/nature09160).
17. Joseph, A. & Turrigiano, G. G. (2017). [All for One But Not One for All:
    Excitatory Synaptic Scaling and Intrinsic Excitability Are Coregulated by
    CaMKIV, Whereas Inhibitory Synaptic Scaling Is Under Independent
    Control](https://www.jneurosci.org/content/37/28/6778).
18. LeCun, Y. et al. (1989). [Backpropagation Applied to Handwritten Zip Code
    Recognition](https://doi.org/10.1162/neco.1989.1.4.541).
19. Rao, R. P. N. & Ballard, D. H. (1999). [Predictive coding in the visual
    cortex: a functional interpretation of some extra-classical receptive-field
    effects](https://doi.org/10.1038/4580).

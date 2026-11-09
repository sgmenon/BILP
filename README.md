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

- **Granule-like predictive trunk.** A large, sparse, spatially local
  population expands sensory input into many candidate features. The analogy
  is sparse expansion and local processing, not a detailed model of cerebellar
  granule-cell anatomy.
- **Golgi-like inhibition.** Some neurons have fixed inhibitory output signs.
  They participate in the same learned graph rather than suppressing winners
  through an external operation. Cerebellar inhibition motivates this design,
  but the implemented connectivity is an abstraction.
- **Purkinje-like side pathway.** Local maxima from predictive microcolumns
  feed a much smaller task-sensitive readout. Its broad convergence and
  learned interpretation are Purkinje-inspired; it is not an anatomical
  Purkinje cell, and the learned embedding is not asserted to live in the
  cerebellum [[12](#references)].
- **Deep-nuclear/output pathway.** The predictive trunk emits a signed
  next-frame residual. Positive and negative channels permit a nonnegative
  connection graph to represent signed change.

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

## Current architecture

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

#### Correction-gated AIS homeostasis

During correction, \(c_j\) is the requested change in neuron \(j\)'s weighted
output \(y_j\). At the final layer it comes directly from the frame-prediction
error; at a hidden layer it is the correction replayed from the layer
downstream. Because the AIS threshold acts before the neuron weight, the model
converts this request to pre-weight units:

\[
e_j=\frac{c_j}{a_j},
\]

where \(a_j\) is the neuron weight and \(e_j\) is the requested change before
that weight. The correction is eligible to move the AIS threshold only when
the neuron was active:

\[
\widetilde e_j=
\begin{cases}
e_j,& r_j>0,\ e_j<0,\\
e_j,& r_j>0,\ e_j>0,\ \theta_j>0,\\
0,&\text{otherwise},
\end{cases}
\qquad
r_j=\operatorname{ReLU}(u_j-\theta_j),
\qquad
y_j=a_jr_j.
\]

Here \(u_j\) is the integrated dendritic drive, \(\theta_j\) is the AIS
threshold, and \(r_j\) is the recorded activation before the neuron weight.

Each neuron keeps a fast recent squared-output estimate \(F_j\), a slower
reference \(S_j\), and a stored AIS proportional gain \(K_{P,\mathrm{AIS},j}\).
The activity histories observe \(y_j^2\) and begin at the same calibrated
value at every depth. The AIS gain begins at the base connection-bias gain and
then changes additively from that shared activity history.

The threshold update is

\[
\theta_j\leftarrow
\max\left(0,\theta_j-K_{P,\mathrm{AIS},j}\widetilde e_j\right),
\]

Here \(K_{P,\mathrm{AIS},j}\) is neuron \(j\)'s stored AIS proportional gain.
Positive correction can lower an existing threshold to recruit the neuron;
negative correction raises the threshold to suppress it. Thus a negative
\(e_j\) remains eligible when \(\theta_j=0\): subtracting a negative value
raises the threshold above zero. A positive \(e_j\) at that floor is ignored
because it would need to lower the threshold below zero to recruit the neuron
further.

The zero lower bound is deliberate for the granule-like trunk. These neurons
are modeled as input-driven rather than spontaneously active, so an AIS
threshold below zero would produce output even when integrated dendritic
drive is zero. A future DCN-like neuron, whose tonic activity is suppressed by
inhibitory input, may instead require a separate neuron class that permits a
negative threshold. An inactive granule-like neuron cannot update its AIS
state in either direction.

The AIS rule adds no separate integral, derivative, learned neuron output
weight, or fixed activity setpoint. Its activity windows regulate only
intrinsic plasticity. Dendritic proportional gains may adapt from correction
persistence, described below, but never from firing activity. This is a
computational hypothesis linking postsynaptic activity history to intrinsic
plasticity, not a claim that the exact molecular pathway is established.

Frame residuals can be positive or negative, so each output pixel has a
positive and negative channel:

\[
\widehat{\Delta x}
=\widehat{\Delta x}^{+}-\widehat{\Delta x}^{-}.
\]

The predicted next frame is the current frame plus this residual.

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

### Purkinje-like side readout

Each predictive hidden layer is divided into spatial microcolumns. A maximum
from each microcolumn feeds a small side tap; taps from all depths are
concatenated and mapped to a task embedding.

The multi-dot embedding contains:

- normalized object count;
- object presence and opacity;
- normalized horizontal and vertical position;
- signed row and column velocity;
- reflecting or wrapping boundary behavior.

Object slots are unordered. Minimum-cost assignment matches predicted slots
to target dots before correction. Position makes identity through time
observable to a future context mechanism, while velocity can disambiguate dots
that meet or cross. The current model does not feed the embedding diffusely
back into the granule predictor. The readout is called Purkinje-like because
it is a broad task-sensitive projection from predictive features; it is not
an anatomical model of one Purkinje cell.

## Local learning rule

### Output correction

For a true residual \(\Delta_{\mathrm{true}}\) and predicted residual
\(\Delta_{\mathrm{predicted}}\), the pixel error is

\[
e=\Delta_{\mathrm{true}}-\Delta_{\mathrm{predicted}}.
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

Positive updates are additive until the weight reaches `1.0`. Depression is
multiplicative, so a connection approaches the configured positive floor
without crossing sign or dying irreversibly. A saturated outward update is
discarded, and only the weight change actually applied is available to deeper
credit propagation.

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

## Experimental record: what has been learned

This section records conclusions rather than every command or intermediate
score. Measurements remain important as evidence, but a result belongs here
only when it changes what the architecture means, supports a mechanism, or
rules out a tempting explanation. Detailed numerical failures are retained in
[Unsuccessful experiments](UNSUCCESSFUL_EXPERIMENTS.md), and viable inactive
mechanisms are retained in
[Alternative designs](ALTERNATIVE_DESIGNS.md).

### The central mechanisms have survived ablation

The strongest evidence for the paradigm is not comparison with a conventional
network that solves a different optimization problem. It is the set of
controlled removals that test whether each proposed local mechanism does
causal work.

- **Hidden local correction is necessary.** On the simplest moving-dot task,
  the full learner reached `74.7%` mean one-step accuracy across five seeds
  after 10,000 observations. Freezing hidden weights and biases while training
  only the output reached `0.08%`; even a 100,000-observation frozen run
  reached only `27.1%` in one seed while the full learner approached `99%`.
  The output layer is not merely reading adequate fixed random features.
- **Integral memory improves the local controller.** In the matched
  residual-state ablation, PI correction reached `46.72%` mean one-step
  accuracy across five seeds versus `33.24%` for proportional-only correction.
  In the wider pruning study, proportional-only reached `89.4%`, PI reached
  `92.0%` without pruning, and PI reached `93.6%` when pruning correctly
  preserved the integral state of surviving edges. Resetting those traces
  reduced performance. This supports the control interpretation: proportional
  correction reacts immediately, while the leaky integral removes persistent
  threshold error and must remain attached to the physical connection.
- **Activity-dependent plasticity regulation matters in deep runs.** Deep and
  long-running models without effective adaptive regulation repeatedly drove
  layers toward saturation, silence, or unstable weight tails. The current
  neuron-shared BCM model remains stable where the per-connection-window
  ablation is weaker: moving the windows onto every edge reduced granule gain
  from `29.7%` to `22.7%`, reduced rollout gain from `31.2%` to `23.7%`, and
  increased later-layer activity. This supports a shared postsynaptic
  metaplasticity signal. It does **not** rehabilitate the older periodic
  fixed-setpoint homeostasis, which often had little measurable effect, and a
  matched current-BCM-versus-no-BCM long run remains an important ablation.
- **Sparse width supplies useful capacity.** On the early deep moving-dot
  experiment, a 50%-local model slightly exceeded the dense ranked-feedback
  control while retaining `7,661` rather than `13,566` connections. Adding
  fixed-sign inhibition to that local graph reached `81.2%` one-step accuracy
  with `8,003` retained connections, compared with `75.6%` for a matched dense
  model with `14,540`. Separate width sweeps showed large gains from increasing
  hidden width on the simple task. These results support wide sparse expansion,
  but do not prove that the current locality fraction is universally optimal.
- **The active path is genuine eligibility, not an optimization shortcut.**
  Updating inactive paths destabilized the simple learner, while early pruning
  also destroyed paths before they could specialize. The surviving rule is
  deliberately asymmetric: only a connection that contributed can receive
  local credit, and permanently silent structure becomes a pruning candidate.

These ablations do not prove the proposed receptor-level interpretation. They
show that the computational counterparts—active-path eligibility, hidden
correction, PI memory, neuron-owned adaptive plasticity, and sparse expansion—
are functional rather than decorative parts of the model.

### Local correction can learn, but credit routing determines depth

The shallow moving-dot experiments established that correcting only the
recorded active path can learn a next-frame residual without autograd. This
does not show that the update follows the gradient; it establishes only that
the local signal contains useful credit on a controlled task.

Approximate inverse replay then reconstructed desired source activity by
dividing desired downstream contribution by recorded weights. It worked
shallowly but became noisy through depth because early downstream weights were
poor and small divisors amplified error. The important failure was not merely
numerical overflow: a locally plausible inverse can ask an earlier layer to
reproduce noise created by an immature later layer.

Plasticity replay replaced reconstructed activation with the weight change
actually requested downstream. Converting that applied change back into a
source request removed the small-weight singularity and kept deeper models
finite. Depth-three learning subsequently exceeded its matched inverse-replay
run. This supports plasticity replay as a stable credit heuristic; it does not
establish gradient equivalence or guarantee that arbitrary depth will help.

### Persistence is a deceptive video solution

A visually convincing prediction was found to contain almost no predicted
residual: the network had largely copied the current frame. That observation
changed the primary metric. Raw next-frame accuracy is insufficient when most
pixels do not move, so the granule score now measures improvement over an
explicit persistence predictor.

The same lesson applies to task embeddings. Count, opacity, and boundary
behavior can be inferred from a mostly static representation. Velocity cannot
be measured from one frame and should not be credited as learned merely
because another feature score is high. Velocity began to become nonzero only
as residual prediction improved, supporting the view that accurate motion
features should emerge from a genuinely predictive trunk rather than a
shortcut readout. It remains unsolved.

An explicit one-cycle temporal-difference operator supplies the information
needed to represent change, but did not by itself solve velocity. The missing
piece may be object binding, correction routing, or longer temporal state.
Adding recurrence or gated memory would answer a different question and is
therefore deferred rather than silently turning the model into an LSTM.

### Spatial topology is part of the inductive bias

Treating a hidden layer as a one-dimensional index destroyed Cartesian
meaning: locality in index space did not consistently mean locality in the
image. Hidden maps now preserve two-dimensional coordinates and contract
toward the output resolution. Local Gaussian connectivity therefore describes
spatial overlap rather than proximity in an arbitrary neuron ordering.

For Cartesian hidden maps, limiting locality to hidden-to-hidden edges was
internally inconsistent. Input and output projections also need the same
spatial interpretation. Sparse moving-dot inputs may require enough initial
overlap to activate the first layer, but “all” now means locality across all
projections, not dense global wiring.

The current high-fan-in experiment tests an important unresolved hypothesis.
A broad initial graph may expose enough candidate features for learning, after
which signed correction and BCM-like plasticity should suppress unhelpful
active paths. Support would require prediction gain to accelerate while edge
activity becomes more selective, followed by a stable plateau. Falling
activity without improving prediction would instead indicate collapse.
Weight saturation alone cannot decide this because many individually bounded
connections can still sum to a large neuron output.

### Two-dot sparsity and pruning campaign

A controlled campaign targeted 90% persistence-relative granule gain on
exactly two dots moving at maximum speed one. It did not reach 90%, but it
raised the best result to `80.8%` and isolated several architectural effects
that had previously been conflated.

A frozen-checkpoint error decomposition found that only `1.56%` of pixels
changed on each transition, while quiet pixels contributed `12.2%` of total
squared error. At that instant, deleting only the observed quiet-pixel error
would not have closed the gap: most measured error was on genuinely moving
pixels, where the model improved over persistence by `47.6%`.

This snapshot does **not** bound what pruning can achieve during continued
learning. Repeatedly removing noisy connections can change later credit
routing, reduce interference, and let useful paths specialize; those indirect
effects can subsequently reduce moving-pixel error as well. The decomposition
motivated separating immediate denoising from trajectory-level pruning
effects, not dismissing pruning as a route toward 90%.

Source-conditional pruning was added so an edge is judged by

\[
\text{conditional activity}
=

\frac{\text{edge activations}}
{\text{times its source was active}},
\]

rather than by activation count divided by all observations. This prevents a
rare but reliable source from being pruned merely because it had few
opportunities. Periodic conditional pruning recovered part of the damage from
overconnected trunks and later preserved the best shallow model's accuracy
while improving throughput. The schedules tested so far did not raise the
predictive ceiling, but they cover only a small part of the possible timing,
threshold, and repeated-specialization behavior.

The decisive topology result was that input, hidden, and output sparsity should
not use one shared fraction. Densifying every layer from 2% to 5–10% harmed
learning. Keeping the predictive expansion sparse while increasing only the
local residual projection raised depth-two granule gain from about `40%` to
`52.7%`. The final hidden representation needed more candidate paths to each
signed output pixel even though earlier layers benefited from sparse
specialization.

Depth then exposed a likely credit-assignment limit, but the first comparison
was not a matched steady-state ablation. With the broader decoder, depth one
reached `73.5%` at 75,000 observations and later reached `76.3%` at 150,000.
Depth two fluctuated around `52–54%` from 120,000 through 150,000 observations,
which is consistent with a plateau. Depth three was still slowly improving,
from roughly `47%` at 120,000 to `49–50%` near 150,000, so its final ceiling was
not established.

The current AIS plus correction-persistence design was subsequently run to
the automatic held-out plateau on the same two-dot, speed-one task with peak
side 50, 2% trunk connectivity, and 16% output connectivity. Depth three
stopped at 62,000 observations with `54.0%` granule gain, `20.0%` rollout gain,
and `95.5%` count accuracy. Depth four stopped at 84,000 with `46.3%` granule
gain, `-13.2%` rollout gain, and `96.4%` count accuracy. Their Purkinje-like
accuracies were nearly tied at `84.4%` and `84.7%`.

Neither network collapsed: depth-four hidden activity remained
`3.6% / 44.4% / 76.9% / 48.7%`. Instead, the deepest dendritic proportional
gain reached its `0.25×` floor in both runs, and adding the fourth layer
reduced prediction while preserving task-readout quality. This is stronger
evidence for a depth credit-assignment and temporal-rollout limitation than
for insufficient observation count. The `80.8%` shallow reference used 8%
sensory connectivity, whereas these deep runs used 2% on every trunk
projection, so the gap is a target rather than a perfectly matched depth
ablation.

Plasticity replay was also rechecked after weight saturation was introduced.
The original rule propagated the requested weight correction divided by the
source activation and weight learning rate. The later implementation
accidentally propagated the weight change actually applied after saturation
and nonlinear depression. That is mathematically different: an outward
request at a saturated weight can become zero before reaching the preceding
layer. A matched ablation compared requested, saturation-bounded, and
actually-applied replay. Their trajectories were effectively identical in the
tested regime: depth two reached `49.6–49.9%` at 50,000 observations, while
depth three reached `36.3–36.6%` at 75,000. This does not make applied replay
the correct rule: most weights were far below saturation, so the experiment
rarely distinguished the signals. Requested replay remains the model rule
because local saturation must not erase corrective pressure on upstream
neurons. Applied replay remains as an ablation; the redundant bounded
intermediate was removed. The deeper credit-assignment problem remains open.

Increasing the shallow sensory connectivity from 2% to 8%
and continuing to 150,000 observations produced the current best:

- one hidden map with side 50;
- 8% input connectivity and 16% output connectivity;
- weight learning rate `0.1`;
- 0.5% minimum conditional activity pruning;
- `80.8%` one-step granule gain and `94.4%` count accuracy.

The pruned and unpruned continuations are nearly tied, while pruning improves
CPU throughput from about `83` to `93` observations per second. This supports
pruning as safe compression and possible noise control, not as the mechanism
responsible for the large accuracy improvement.

A later width-and-skip experiment used the current AIS and
correction-persistence rules with exactly two speed-one dots, 8% sensory
connectivity, base weight gain `0.1`, and peak side 100. To keep output fan-in
approximately constant as the temporal granule representation grew from 5,000
to 20,000 values, output connectivity was reduced from 16% to 4%. Retaining
16% produced four times the fan-in and severe initial error; base gain `0.4`
drove half the output weights to their minimum.

With the scaled sparse topology, the one-layer model plateaued at `79.8%` on
the 64-clip evaluation, with a best eight-clip progress probe of `82.3%`. A
two-layer `100 → 16` model whose output received both granule maps plateaued
at `80.1%`, with a best probe of `82.2%`. This is a tie, not evidence that the
second layer improved prediction. It does show that a direct first-map output
path can preserve shallow accuracy despite adding a sequential transform.
The second projection's median weight fell to `0.0026`, suggesting that the
model mostly suppressed it and relied on the wide direct path.

The skip model reduced throughput from `29.25` to `23.02` observations per
second. Rollout remained catastrophically below persistence (`-406.6%` for
one layer and `-392.6%` with the skip), and velocity remained `0%`. Width
therefore supplied one-step representational capacity, but neither width nor
the extra nonlinear map supplied temporal state.

Increasing the one-layer side from 100 to 200 created 80,000 temporal granule
outputs. Output connectivity was reduced again from 4% to 1%, preserving
roughly the same active output fan-in. The side-100 base weight gain of `0.1`
became unstable after about 4,000 observations, despite the preserved fan-in.
A width-scaled gain of `0.025` was stable and plateaued at `78.1%`; an
intermediate `0.05` plateaued at `77.4%`. Their best progress probes were
`79.1%` and `79.6%`, both below side 100's `82.3%`.

Side 200 therefore supplies no measured accuracy benefit on this task and
requires a smaller absolute correction gain. Its stable run processed about
`11.8` observations per second, versus `29.25` for side 100. Wider remains a
capacity and possible generalization hypothesis, not a monotonic accuracy
rule; side 100 is the current practical point for this benchmark.

### What makes the two-dot task difficult

The one-dot and two-dot results are not a pure object-count comparison. The
original one-dot task has one fixed-intensity pixel, unit-speed motion, and
reflection. The two-dot task adds independently sampled directions, axial and
diagonal motion, variable intensity, possible occlusion, and two boundary
rules. Its spatial weights are local but location-specific, so it cannot reuse
a learned motion feature everywhere as a convolution would.

A 20,000-observation screen added these factors in stages while holding the
one-layer side-50 trunk, seed, and learning parameters fixed:

- one fixed-intensity dot with fixed initial velocity and reflection: `99.1%`
  granule score;
- two such dots: `92.6%`;
- randomized axial/diagonal velocities and directions: `75.6%`;
- variable intensity: `73.9%`;
- allowing overlap with maximum-intensity rendering: `74.0%`;
- mixed reflection and wrapping: `68.4%`.

These are early matched trajectories, not claims about steady-state ceilings.
They nevertheless isolate the dominant immediate cost: motion diversity
caused a 17-point drop, larger than the 6.5-point cost of adding the second
fixed-motion dot. Variable intensity was a smaller cost, overlap was
indistinguishable at this observation budget, and mixed boundary physics cost
another 5.6 points. This explains why merely adding parameters did not recover
one-dot accuracy: the harder task asks location-specific paths to cover many
more motion and transition cases.

All six Purkinje-like readouts still reported `0%` exact velocity accuracy.
Even the fixed-velocity controls decoded zero velocity, with the exact
zero-predictor MAE (`0.5` for the fixed axial controls and `0.75` after adding
one diagonal motion). Granule accuracy is therefore not the only missing
ingredient. The present ten-neuron task tap and its temporal-difference output
have not formed an effective velocity pathway even when the predictive trunk
is `99.1%` better than persistence.

Increasing the tap from 10 to 25 and 50 neurons tested whether this was only a
Purkinje-width bottleneck. On the fixed one-dot control, all three trunks
reached about `99.1–99.2%`. Wider taps substantially improved the aggregate
task embedding: Purkinje accuracy rose from `66.4%` to `76.8%` and `82.8%`,
and count accuracy rose from `63.1%` to `93.8%` and `100%`. Velocity,
however, remained exactly `0%` with a rounded velocity MAE of `0.5` in every
case. More task neurons help static feature capacity but do not by themselves
repair the temporal pathway.

Diffuse embedding-to-granule recurrence was tested and removed because it
degraded the working predictor without producing velocity. Its initialization
controls and quantitative results are retained in
`UNSUCCESSFUL_EXPERIMENTS.md`. Future context work should preserve the granule
predictor and use previous object slots to select spatial evidence inside the
Purkinje-like pathway.

The result also reveals a major unresolved trade-off: autoregressive rollout
is much worse than persistence and velocity remains `0%`. The shallow model
learns a strong one-step residual without learning stable dynamics. Deeper
models retain better distributed task features but currently lose predictive
credit through the stack.

### Predictive bottlenecks and task bottlenecks are different

Max pooling over a microcolumn before the Purkinje-like task readout is useful:
it converts many local predictive features into a compact task input and
changes which representation the task pathway learns from.

Putting the same bottleneck inside the residual-prediction path was harmful.
Fixed and learned bottlenecks reduced predictive accuracy, and a final
256-value max pool merely inserted another predictive layer in front of an
output that was already 16×16. The experiment clarified that task-side
compression is not free compression of the predictive trunk. Pooling also
changes learning whenever it changes the forward representation and resulting
error; only a purely diagnostic visualization pool is learning-neutral.

### Homeostasis must regulate plasticity without erasing memory

Periodic fixed-setpoint homeostasis did not stabilize the saturated middle
layers at the tested gains. Additive threshold offsets were also conceptually
wrong for preserving learned relative strengths: they can erase the history
that made one connection weak and another strong. Multiplicative scaling
preserves ratios, but a fixed activity target remained an external control
loop with little measured benefit.

Neuron-shared BCM-like state produced the stronger result. It stores one
recent activity estimate and one slower reference per postsynaptic neuron.
Moving those two windows onto every connection increased memory and compute,
weakened aggregate regulation, and degraded prediction. The active rule uses
the neuron-owned ratio only to regulate AIS-threshold plasticity; dendritic
weights, biases, PI state, eligibility, and correction remain per connection.

The rule does not rescue dead neurons by design. The current hypothesis is
that persistently silent neurons represent unused capacity and may eventually
be pruned. That simplification is acceptable for the toy model, but it is not
a claim that biological homeostasis permits irreversible neuronal death.

### Correction-gated AIS homeostasis improves depth stability

A matched two-dot ablation used peak side 50, 2% trunk connectivity, 16%
output connectivity, weight rate 0.1, seed 3, and the same training stream.
The dendritic control reached `51.5%` at depth two and `44.0%` at depth three
after 100,000 observations; a depth-four control reached `6.2%` at 50,000.

Correction-gated AIS homeostasis reached:

- at 50,000 observations: depth two `49.9%`, depth three `41.4%`, and depth
  four `23.9%`;
- at 100,000: depth two `54.1%`, depth three `50.4%`, and depth four `35.7%`;
- at 150,000: depth two `56.1%`, depth three `54.3%`, and depth four `41.5%`.

Depth three therefore finished only 1.8 points behind depth two at 150,000,
while depth four continued improving. This does not establish equal asymptotic
ceilings, but it shows that the earlier depth penalty was not simply an
unavoidable consequence of adding layers. The corresponding count scores at
150,000 were `93.9%`, `96.7%`, and `95.9%`; velocity remained `0%`.

The fast/slow activity implementation was also ablated at depth three using
parallel EMAs of the same squared output. At 50,000 observations, slow gains
of `0.00005`, `0.000091`, and `0.0002` reached `40.8%`, `40.5%`, and `40.6%`
respectively; the matched cascaded-EMA run reached `40.8%`. The simpler
parallel form therefore preserved prediction in this screen. The slow gain
materially changed final-layer activity (`38.5%`, `42.3%`, and `48.4%`) even
though accuracy was tied.

Replacing the instantaneous multiplier with stored additive neuron gains made
dendritic coupling testable. On the harder default 2–6-dot, speed-three task,
depth three with side 41 collapsed to `-1.4%` by 30,000 observations when
dendritic gains remained fixed. Sharing the neuron gains with dendritic bias
and weight plasticity reached `22.8%`, `25.7%`, and `28.3%` with relative gain
floors of `0`, `0.1`, and `0.25`. A zero floor allowed most deep-layer gains
to become zero and permanently stop plasticity.

The gain-adaptation rate then exposed a task-dependent trade-off. With the
`0.25` floor, rates `0.000091`, `0.00005`, and `0.00002` reached `28.3%`,
`29.8%`, and `30.7%` on the hard task at 30,000 observations. On the simpler
two-dot task they reached `38.4%`, `39.8%`, and `42.8%` at 50,000. Disabling
dendritic coupling reached `49.6%` on the simple task but collapsed on the hard
task. This mechanism prevented collapse, but firing activity is not a direct
measure of whether dendritic task correction is too weak or oscillatory. It
also slowed the simple task substantially. Activity-driven dendritic gain
adaptation and its switch were therefore removed from the active model and
preserved in [Alternative designs](ALTERNATIVE_DESIGNS.md). Activity history
still regulates only AIS plasticity.

A later matched sweep exposed an important confound in the collapse result:
the old fixed-gain run had extremely sparse output fan-in. With output
connectivity raised to `0.16`, fixed weight gains `0.3` and `0.4` remained
stable and reached `33.2%` and `33.3%` at 30,000 observations. The
conservative `0.1` default was therefore unnecessarily slow.

Correction-persistence adaptation was then tested from the faster `0.4` base
gain. Adaptation rates `0.0001`, `0.0003`, and `0.001` reached `33.9%`,
`35.1%`, and `35.2%`. The `0.001` run drove the deepest two median gains to
their `0.25×` floor and had weaker rollout gain (`34.8%`) than `0.0003`
(`36.0%`). The active multi-dot defaults are therefore weight gain `0.4`,
correction-persistence rate `0.0003`, and output connectivity `0.16`. This
controller cost about 13% throughput in the matched concurrent screen; it is
optional in the reusable predictor.

Two nearby mechanisms were informative but were not retained. A separate
task-error AIS PID plus learned neuron gain left depth-three prediction
essentially tied with control (`43.8%` versus `44.0%` at 100,000) while adding
state and compute. Updating AIS threshold continuously from fast/slow activity
mismatch degraded depth three to `28.9%` and depth four to `4.7%` at 100,000:
the activity ratio is useful as a gain on eligible task correction, not as an
independent error accumulated every cycle.

AIS currently adds CPU work because vectorized kernels still evaluate every
physical edge even when its source output is zero. Semantic eligibility skips
learning updates and upstream correction, but it does not skip tensor
operations. Compute recovery requires physical pruning or an execution
backend that can efficiently omit inactive-source edges.

### Saturation and anti-windup bound parameters, not the whole network

Long runs exposed a small tail of rapidly growing weights even when most
connections remained modest. Capping weight at `1.0` and discarding outward
updates at saturation prevents unbounded synaptic efficacy. Bounding the PI
integral and decaying it every cycle prevents integral windup.

These protections made higher learning-rate experiments finite, but did not
make larger rates monotonically better. With high local fan-in, excessive
weight rate drove later layers quiet and reduced prediction. The lesson is
that saturation is a safety boundary, not a substitute for learning-rate
selection or aggregate activity regulation.

### Inhibition must be learned in the same graph

Hard winner-take-all suppression and broader inhibitory fan-out both appeared
biologically tempting but performed poorly. An external winner mask made the
forward operator discontinuous in a way the correction rule did not represent.
Broad inhibitory fan-out gave each inhibitory source many additional and
potentially conflicting local correction requests without resolving middle
layer saturation.

The active abstraction keeps fixed excitatory or inhibitory output sign and
learns each connection's efficacy and threshold through the same graph.
Initialization balances sampled excitatory and inhibitory contribution. This
does not establish the correct cerebellar inhibitory ratio or fan-out; it only
rules out the tested forms of indiscriminate extra inhibition.

Replacing the earlier explicit `TemporalDifferenceLayer` with the Layer 0
opponent inhibitory feedback loop and multi-frame scene calibration confirmed
that the first hidden layer learns to be functionally equivalent through
ordinary local plasticity. On the 40,000-observation two-dot benchmark
(`--minimum-dots 2 --maximum-dots 2 --maximum-speed 1 --fixed-intensity
--boundary-mode reflect --fixed-velocities --disallow-overlaps`), the learned
inhibitory feedback loop matched the removed temporal-difference operator
within sampling noise (`74.2%` versus `74.5%` peak progress-probe granule
score, `68.1%` versus `68.8%` 32-clip held-out granule score, `86.5%` versus
`87.1%` Purkinje accuracy, `91.6%` versus `92.2%` count accuracy, `0.718`
versus `0.768` bounce target MAE, and `3.6% / 30.6%` versus `3.6% / 30.8%`
hidden activity).

### Pruning is useful after specialization, destructive before it

Early inactive-edge pruning caused downstream activity to collapse before
features could mature. Long-history pruning can remove never-used edges with
little immediate metric loss, but unconditional activation frequency is a
poor criterion for sparse inputs: a useful edge cannot activate when its
source is absent. Future pruning should measure activity conditional on source
opportunity and should not be confused with the BCM plasticity mechanism.

Pruning also exposed a state-identity requirement. Rebuilding edge arrays once
reset surviving PI traces and damaged learning. Connection-local memory must
follow the surviving physical connection through compaction.

### Width, depth, and conventional baselines answer different questions

Wider models generally expose more candidate features and improve early
granule learning, at substantial CPU cost. Deeper models converge more slowly
and previously failed through unstable credit propagation. Their newer stable
trajectories justify longer experiments, but do not yet show that depth is
more sample-efficient than width.

The supervised ConvLSTM baseline learns the embedding much faster with
backpropagation and convolutional weight sharing. It solves a different
optimization problem, has a different inductive bias, and receives direct
labels on every transition. It is useful context but is not the central test of
the hypothesis. Notably, it also failed to learn velocity in the current
benchmark, so velocity is not yet evidence against the local rule
specifically. The decisive comparisons for Backout Backprop are controlled
ablations of its own mechanisms.

### Physion remains part of the research program

Physion is not a discarded task. It tests whether mechanisms found on moving
dots survive richer object appearance, occlusion, contact, and camera
structure. Current Physion results are preliminary, so moving dots remain the
mechanism-discovery environment. The intended progression is to lock down a
stable local rule on controlled motion, then test frozen and task-adapted
predictive trunks on Physion without feeding simulator metadata into the
predictive path.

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
- `experiments/moving_dot/`: shallow, deep, multi-dot, and ConvLSTM benchmarks.
- `experiments/video/`: Physion and generic video experiments.
- `tests/`: deterministic unit and integration tests.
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

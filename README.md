# Backout Backprop

Backout Backprop is a computational hypothesis for how a cerebellum-inspired
network could learn continuously from local biological mechanisms. It is a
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
  omits receptor kinetics and synapse morphology.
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
- Calcium buffering, including calbindin dynamics in Purkinje cells, motivates
  the possibility of derivative-like damping [[9](#references)]. This remains
  a weak hypothesis because calcium follows membrane and spike dynamics, not
  the derivative of prediction error. The active model has no \(K_D\) term.

For an overactive neuron, the current BCM-like multiplier is sign-sensitive.
It reduces effective proportional and weight gain when correction requests
further strengthening, while increasing those gains when correction requests
weakening. For an underactive neuron it does the converse. This is the active
homeostatic mechanism: it changes plasticity, not activation directly, and it
does not impose a fixed firing-rate target.

## Current architecture

### Connection and neuron equations

Every physical connection from source neuron \(i\) to target neuron \(j\)
stores a weight \(w_{ij}\), bias \(b_{ij}\), and PI integral \(I_{ij}\).
Every target neuron stores two activity averages used by BCM-like plasticity.

The connection contribution is

\[
q_{ij}=\operatorname{ReLU}(w_{ij}x_i-b_{ij}),
\]

where:

- \(x_i\) is the recorded output of source neuron \(i\);
- \(w_{ij}\) is the learned strength of connection \(i\rightarrow j\);
- \(b_{ij}\) is that connection's learned activation threshold;
- \(q_{ij}\) is the nonnegative contribution sent over the connection.

The target neuron computes

\[
y_j=\operatorname{ReLU}\left(\sum_i s_iq_{ij}\right),
\]

where \(s_i\) is the source neuron's fixed outgoing sign: \(+1\) for
excitatory neurons and \(-1\) for inhibitory neurons. There is no learned
neuron-wide gain and no output clamp. Weight values are bounded above by
`1.0`; connection biases are currently clamped at zero.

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

Connections are sampled with two-dimensional Gaussian locality. Cartesian
models apply locality to input, hidden, and output projections; a
hidden-only locality scope would break the spatial interpretation.

The first hidden stage stores its previous raw output and emits interleaved
positive and negative one-cycle differences. Ordinary later hidden layers are
stateless between frames. This explicit delay is a model component, not a
claim that an ordinary biological neuron is an LSTM.

### Purkinje-like side readout

Each predictive hidden layer is divided into spatial microcolumns. A maximum
from each microcolumn feeds a small side tap; taps from all depths are
concatenated and mapped to a task embedding.

The multi-dot embedding contains:

- normalized object count;
- object presence and opacity;
- signed row and column velocity;
- reflecting or wrapping boundary behavior.

Object slots are unordered. Minimum-cost assignment matches predicted slots
to target dots before correction. The readout is called Purkinje-like because
it is a broad task-sensitive projection from predictive features. It is not
an anatomical model of a Purkinje cell or cerebellar circuit.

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
- \(c_{ij}[t]\) is the signed correction reaching connection \(i\rightarrow j\);
- \(\lambda\) is the passive integral-decay factor;
- \(I_{\max}\) is the anti-windup limit.

The connection bias update is

\[
\Delta b_{ij}
=g_jK_Pc_{ij}+K_II_{ij},
\qquad
b_{ij}\leftarrow\max(0,b_{ij}-\Delta b_{ij}),
\]

where:

- \(K_P\) is the base proportional gain;
- \(K_I\) is the fixed integral gain;
- \(g_j\) is target neuron \(j\)'s BCM-like adaptive multiplier.

The proportional term reacts immediately. The integral term accumulates
persistent correction, decays during inactivity, and unwinds when correction
changes sign. The integral is per connection; \(K_I\) itself is not adaptive.

### Neuron-shared BCM-like adaptation

Every target neuron tracks two activity timescales from its output \(y_j\):

\[
A_j[t]
=(1-\alpha)A_j[t-1]+\alpha y_j[t]^2,
\]

\[
\Theta_j[t]
=(1-\beta)\Theta_j[t-1]+\beta A_j[t],
\]

where:

- \(A_j\) is the fast exponential moving average of recent squared neuron
  output;
- \(\Theta_j\) is the slower moving baseline;
- \(\alpha=0.001\) is the fast averaging gain;
- \(\beta=0.0001\) is the slow averaging gain.

The activity ratio is

\[
r_j
=\sqrt{
\frac{A_j+\epsilon_A}
{\Theta_j+\epsilon_A}
},
\]

where \(\epsilon_A\) is a small layer-relative floor that prevents division by
zero.

The same ratio is computed once and reused for bias proportional correction
and weight correction. For a positive target correction, the multiplier is
the bounded reciprocal of \(r_j\), with a maximum of `1×`. For a negative
target correction, it is bounded \(r_j\), with a maximum of `4×`. Both
directions have a minimum multiplier of `0.25×`. The resulting \(g_j\) is
shared by every incoming connection of neuron \(j\); each connection still
has its own correction, eligibility, weight, bias, and PI integral.
These limits saturate the plasticity gain, not \(y_j\). The active model has no
separate fixed firing-rate setpoint, periodic probe, or direct homeostatic
weight rescaling.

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
=\eta_w g_js_i c_j x_i,
\]

where:

- \(\eta_w\) is the fixed base weight-learning rate;
- \(g_j\) is the target neuron's shared BCM multiplier;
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
  plasticity gain, but the numerical `0.25×–4×` limits are engineering choices.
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
- The explicit temporal-difference layer is engineered state. Its biological
  substrate remains unresolved.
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

Neuron-shared BCM-like adaptation produced the stronger result. It stores one
recent activity estimate and one slower threshold per postsynaptic neuron,
then modulates both proportional bias correction and weight correction.
Moving those two windows onto every connection increased memory and compute,
weakened aggregate regulation, and degraded prediction. This supports
postsynaptic ownership of the sliding threshold while retaining weights,
biases, PI state, eligibility, and applied correction at each connection.

The rule does not rescue dead neurons by design. The current hypothesis is
that persistently silent neurons represent unused capacity and may eventually
be pruned. That simplification is acceptable for the toy model, but it is not
a claim that biological homeostasis permits irreversible neuronal death.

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

Initialization uses unlabeled frame pairs to calibrate connection biases and
active fan-in. Signed hidden transitions additionally normalize expected
excitatory and inhibitory contribution.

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

- `experiments/common/`: sparse connections, PI correction, temporal operators.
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

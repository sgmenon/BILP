# Research Journal & Experimental Record

This document records the experimental campaign findings, ablation studies, and architectural lessons learned during the development of Backout Backprop. Detailed numerical failures are retained in [Unsuccessful experiments](UNSUCCESSFUL_EXPERIMENTS.md), and viable inactive mechanisms are retained in [Alternative designs](ALTERNATIVE_DESIGNS.md).

---

## Experimental record: what has been learned

This section records conclusions rather than every command or intermediate score. Measurements remain important as evidence, but a result belongs here only when it changes what the architecture means, supports a mechanism, or rules out a tempting explanation.

### The central mechanisms have survived ablation

The strongest evidence for the paradigm is not comparison with a conventional network that solves a different optimization problem. It is the set of controlled removals that test whether each proposed local mechanism does causal work.

- **Hidden local correction is necessary.** On the simplest moving-dot task, the full learner reached `74.7%` mean one-step accuracy across five seeds after 10,000 observations. Freezing hidden weights and biases while training only the output reached `0.08%`; even a 100,000-observation frozen run reached only `27.1%` in one seed while the full learner approached `99%`. The output layer is not merely reading adequate fixed random features.
- **Integral memory improves the local controller.** In the matched residual-state ablation, PI correction reached `46.72%` mean one-step accuracy across five seeds versus `33.24%` for proportional-only correction. In the wider pruning study, proportional-only reached `89.4%`, PI reached `92.0%` without pruning, and PI reached `93.6%` when pruning correctly preserved the integral state of surviving edges. Resetting those traces reduced performance. This supports the control interpretation: proportional correction reacts immediately, while the leaky integral removes persistent threshold error and must remain attached to the physical connection.
- **Activity-dependent plasticity regulation matters in deep runs.** Deep and long-running models without effective adaptive regulation repeatedly drove layers toward saturation, silence, or unstable weight tails. The current neuron-shared BCM model remains stable where the per-connection-window ablation is weaker: moving the windows onto every edge reduced granule gain from `29.7%` to `22.7%`, reduced rollout gain from `31.2%` to `23.7%`, and increased later-layer activity. This supports a shared postsynaptic metaplasticity signal. It does **not** rehabilitate the older periodic fixed-setpoint homeostasis, which often had little measurable effect, and a matched current-BCM-versus-no-BCM long run remains an important ablation.
- **Sparse width supplies useful capacity.** On the early deep moving-dot experiment, a 50%-local model slightly exceeded the dense ranked-feedback control while retaining `7,661` rather than `13,566` connections. Adding fixed-sign inhibition to that local graph reached `81.2%` one-step accuracy with `8,003` retained connections, compared with `75.6%` for a matched dense model with `14,540`. Separate width sweeps showed large gains from increasing hidden width on the simple task. These results support wide sparse expansion, but do not prove that the current locality fraction is universally optimal.
- **The active path is genuine eligibility, not an optimization shortcut.** Updating inactive paths destabilized the simple learner, while early pruning also destroyed paths before they could specialize. The surviving rule is deliberately asymmetric: only a connection that contributed can receive local credit, and permanently silent structure becomes a pruning candidate.

These ablations do not prove the proposed receptor-level interpretation. They show that the computational counterparts—active-path eligibility, hidden correction, PI memory, neuron-owned adaptive plasticity, and sparse expansion—are functional rather than decorative parts of the model.

### Local correction can learn, but credit routing determines depth

The shallow moving-dot experiments established that correcting only the recorded active path can learn a next-frame residual without autograd. This does not show that the update follows the gradient; it establishes only that the local signal contains useful credit on a controlled task.

Approximate inverse replay then reconstructed desired source activity by dividing desired downstream contribution by recorded weights. It worked shallowly but became noisy through depth because early downstream weights were poor and small divisors amplified error. The important failure was not merely numerical overflow: a locally plausible inverse can ask an earlier layer to reproduce noise created by an immature later layer.

Plasticity replay replaced reconstructed activation with the weight change actually requested downstream. Converting that applied change back into a source request removed the small-weight singularity and kept deeper models finite. Depth-three learning subsequently exceeded its matched inverse-replay run. This supports plasticity replay as a stable credit heuristic; it does not establish gradient equivalence or guarantee that arbitrary depth will help.

### Persistence is a deceptive video solution

A visually convincing prediction was found to contain almost no predicted residual: the network had largely copied the current frame. That observation changed the primary metric. Raw next-frame accuracy is insufficient when most pixels do not move, so the granule score now measures improvement over an explicit persistence predictor.

The same lesson applies to task embeddings. Count, opacity, and boundary behavior can be inferred from a mostly static representation. Velocity cannot be measured from one frame and should not be credited as learned merely because another feature score is high. Velocity began to become nonzero only as residual prediction improved, supporting the view that accurate motion features should emerge from a genuinely predictive trunk rather than a shortcut readout. It remains unsolved.

An explicit one-cycle temporal-difference operator supplies the information needed to represent change, but did not by itself solve velocity. The missing piece may be object binding, correction routing, or longer temporal state. Adding recurrence or gated memory would answer a different question and is therefore deferred rather than silently turning the model into an LSTM.

### Spatial topology is part of the inductive bias

Treating a hidden layer as a one-dimensional index destroyed Cartesian meaning: locality in index space did not consistently mean locality in the image. Hidden maps now preserve two-dimensional coordinates and contract toward the output resolution. Local Gaussian connectivity therefore describes spatial overlap rather than proximity in an arbitrary neuron ordering.

For Cartesian hidden maps, limiting locality to hidden-to-hidden edges was internally inconsistent. Input and output projections also need the same spatial interpretation. Sparse moving-dot inputs may require enough initial overlap to activate the first layer, but “all” now means locality across all projections, not dense global wiring.

The current high-fan-in experiment tests an important unresolved hypothesis. A broad initial graph may expose enough candidate features for learning, after which signed correction and BCM-like plasticity should suppress unhelpful active paths. Support would require prediction gain to accelerate while edge activity becomes more selective, followed by a stable plateau. Falling activity without improving prediction would instead indicate collapse. Weight saturation alone cannot decide this because many individually bounded connections can still sum to a large neuron output.

### Two-dot sparsity and pruning campaign

A controlled campaign targeted 90% persistence-relative granule gain on exactly two dots moving at maximum speed one. It did not reach 90%, but it raised the best result to `80.8%` and isolated several architectural effects that had previously been conflated.

A frozen-checkpoint error decomposition found that only `1.56%` of pixels changed on each transition, while quiet pixels contributed `12.2%` of total squared error. At that instant, deleting only the observed quiet-pixel error would not have closed the gap: most measured error was on genuinely moving pixels, where the model improved over persistence by `47.6%`.

This snapshot does **not** bound what pruning can achieve during continued learning. Repeatedly removing noisy connections can change later credit routing, reduce interference, and let useful paths specialize; those indirect effects can subsequently reduce moving-pixel error as well. The decomposition motivated separating immediate denoising from trajectory-level pruning effects, not dismissing pruning as a route toward 90%.

Source-conditional pruning was added so an edge is judged by

\[
\text{conditional activity} = \frac{\text{edge activations}}{\text{times its source was active}},
\]

rather than by activation count divided by all observations. This prevents a rare but reliable source from being pruned merely because it had few opportunities. Periodic conditional pruning recovered part of the damage from overconnected trunks and later preserved the best shallow model's accuracy while improving throughput. The schedules tested so far did not raise the predictive ceiling, but they cover only a small part of the possible timing, threshold, and repeated-specialization behavior.

The decisive topology result was that input, hidden, and output sparsity should not use one shared fraction. Densifying every layer from 2% to 5–10% harmed learning. Keeping the predictive expansion sparse while increasing only the local residual projection raised depth-two granule gain from about `40%` to `52.7%`. The final hidden representation needed more candidate paths to each signed output pixel even though earlier layers benefited from sparse specialization.

Depth then exposed a likely credit-assignment limit, but the first comparison was not a matched steady-state ablation. With the broader decoder, depth one reached `73.5%` at 75,000 observations and later reached `76.3%` at 150,000. Depth two fluctuated around `52–54%` from 120,000 through 150,000 observations, which is consistent with a plateau. Depth three was still slowly improving, from roughly `47%` at 120,000 to `49–50%` near 150,000, so its final ceiling was not established.

The current AIS plus correction-persistence design was subsequently run to the automatic held-out plateau on the same two-dot, speed-one task with peak side 50, 2% trunk connectivity, and 16% output connectivity. Depth three stopped at 62,000 observations with `54.0%` granule gain, `20.0%` rollout gain, and `95.5%` count accuracy. Depth four stopped at 84,000 with `46.3%` granule gain, `-13.2%` rollout gain, and `96.4%` count accuracy. Their Purkinje-like accuracies were nearly tied at `84.4%` and `84.7%`.

Neither network collapsed: depth-four hidden activity remained `3.6% / 44.4% / 76.9% / 48.7%`. Instead, the deepest dendritic proportional gain reached its `0.25×` floor in both runs, and adding the fourth layer reduced prediction while preserving task-readout quality. This is stronger evidence for a depth credit-assignment and temporal-rollout limitation than for insufficient observation count. The `80.8%` shallow reference used 8% sensory connectivity, whereas these deep runs used 2% on every trunk projection, so the gap is a target rather than a perfectly matched depth ablation.

Plasticity replay was also rechecked after weight saturation was introduced. The original rule propagated the requested weight correction divided by the source activation and weight learning rate. The later implementation accidentally propagated the weight change actually applied after saturation and nonlinear depression. That is mathematically different: an outward request at a saturated weight can become zero before reaching the preceding layer. A matched ablation compared requested, saturation-bounded, and actually-applied replay. Their trajectories were effectively identical in the tested regime: depth two reached `49.6–49.9%` at 50,000 observations, while depth three reached `36.3–36.6%` at 75,000. This does not make applied replay the correct rule: most weights were far below saturation, so the experiment rarely distinguished the signals. Requested replay remains the model rule because local saturation must not erase corrective pressure on upstream neurons. Applied replay remains as an ablation; the redundant bounded intermediate was removed. The deeper credit-assignment problem remains open.

Increasing the shallow sensory connectivity from 2% to 8% and continuing to 150,000 observations produced the current best:

- one hidden map with side 50;
- 8% input connectivity and 16% output connectivity;
- weight learning rate `0.1`;
- 0.5% minimum conditional activity pruning;
- `80.8%` one-step granule gain and `94.4%` count accuracy.

The pruned and unpruned continuations are nearly tied, while pruning improves CPU throughput from about `83` to `93` observations per second. This supports pruning as safe compression and possible noise control, not as the mechanism responsible for the large accuracy improvement.

A later width-and-skip experiment used the current AIS and correction-persistence rules with exactly two speed-one dots, 8% sensory connectivity, base weight gain `0.1`, and peak side 100. To keep output fan-in approximately constant as the temporal granule representation grew from 5,000 to 20,000 values, output connectivity was reduced from 16% to 4%. Retaining 16% produced four times the fan-in and severe initial error; base gain `0.4` drove half the output weights to their minimum.

With the scaled sparse topology, the one-layer model plateaued at `79.8%` on the 64-clip evaluation, with a best eight-clip progress probe of `82.3%`. A two-layer `100 → 16` model whose output received both granule maps plateaued at `80.1%`, with a best probe of `82.2%`. This is a tie, not evidence that the second layer improved prediction. It does show that a direct first-map output path can preserve shallow accuracy despite adding a sequential transform. The second projection's median weight fell to `0.0026`, suggesting that the model mostly suppressed it and relied on the wide direct path.

The skip model reduced throughput from `29.25` to `23.02` observations per second. Rollout remained catastrophically below persistence (`-406.6%` for one layer and `-392.6%` with the skip), and velocity remained `0%`. Width therefore supplied one-step representational capacity, but neither width nor the extra nonlinear map supplied temporal state.

Increasing the one-layer side from 100 to 200 created 80,000 temporal granule outputs. Output connectivity was reduced again from 4% to 1%, preserving roughly the same active output fan-in. The side-100 base weight gain of `0.1` became unstable after about 4,000 observations, despite the preserved fan-in. A width-scaled gain of `0.025` was stable and plateaued at `78.1%`; an intermediate `0.05` plateaued at `77.4%`. Their best progress probes were `79.1%` and `79.6%`, both below side 100's `82.3%`.

Side 200 therefore supplies no measured accuracy benefit on this task and requires a smaller absolute correction gain. Its stable run processed about `11.8` observations per second, versus `29.25` for side 100. Wider remains a capacity and possible generalization hypothesis, not a monotonic accuracy rule; side 100 is the current practical point for this benchmark.

### What makes the two-dot task difficult

The one-dot and two-dot results are not a pure object-count comparison. The original one-dot task has one fixed-intensity pixel, unit-speed motion, and reflection. The two-dot task adds independently sampled directions, axial and diagonal motion, variable intensity, possible occlusion, and two boundary rules. Its spatial weights are local but location-specific, so it cannot reuse a learned motion feature everywhere as a convolution would.

A 20,000-observation screen added these factors in stages while holding the one-layer side-50 trunk, seed, and learning parameters fixed:

- one fixed-intensity dot with fixed initial velocity and reflection: `99.1%` granule score;
- two such dots: `92.6%`;
- randomized axial/diagonal velocities and directions: `75.6%`;
- variable intensity: `73.9%`;
- allowing overlap with maximum-intensity rendering: `74.0%`;
- mixed reflection and wrapping: `68.4%`.

These are early matched trajectories, not claims about steady-state ceilings. They nevertheless isolate the dominant immediate cost: motion diversity caused a 17-point drop, larger than the 6.5-point cost of adding the second fixed-motion dot. Variable intensity was a smaller cost, overlap was indistinguishable at this observation budget, and mixed boundary physics cost another 5.6 points. This explains why merely adding parameters did not recover one-dot accuracy: the harder task asks location-specific paths to cover many more motion and transition cases.

All six Purkinje-like readouts still reported `0%` exact velocity accuracy. Even the fixed-velocity controls decoded zero velocity, with the exact zero-predictor MAE (`0.5` for the fixed axial controls and `0.75` after adding one diagonal motion). Granule accuracy is therefore not the only missing ingredient. The present ten-neuron task tap and its temporal-difference output have not formed an effective velocity pathway even when the predictive trunk is `99.1%` better than persistence.

Increasing the tap from 10 to 25 and 50 neurons tested whether this was only a Purkinje-width bottleneck. On the fixed one-dot control, all three trunks reached about `99.1–99.2%`. Wider taps substantially improved the aggregate task embedding: Purkinje accuracy rose from `66.4%` to `76.8%` and `82.8%`, and count accuracy rose from `63.1%` to `93.8%` and `100%`. Velocity, however, remained exactly `0%` with a rounded velocity MAE of `0.5` in every case. More task neurons help static feature capacity but do not by themselves repair the temporal pathway.

Diffuse embedding-to-granule recurrence was tested and removed because it degraded the working predictor without producing velocity. Its initialization controls and quantitative results are retained in `UNSUCCESSFUL_EXPERIMENTS.md`. Future context work should preserve the granule predictor and use previous object slots to select spatial evidence inside the Purkinje-like pathway.

The result also reveals a major unresolved trade-off: autoregressive rollout is much worse than persistence and velocity remains `0%`. The shallow model learns a strong one-step residual without learning stable dynamics. Deeper models retain better distributed task features but currently lose predictive credit through the stack.

### Predictive bottlenecks and task bottlenecks are different

Max pooling over a microcolumn before the Purkinje-like task readout is useful: it converts many local predictive features into a compact task input and changes which representation the task pathway learns from.

Putting the same bottleneck inside the residual-prediction path was harmful. Fixed and learned bottlenecks reduced predictive accuracy, and a final 256-value max pool merely inserted another predictive layer in front of an output that was already 16×16. The experiment clarified that task-side compression is not free compression of the predictive trunk. Pooling also changes learning whenever it changes the forward representation and resulting error; only a purely diagnostic visualization pool is learning-neutral.

### Homeostasis must regulate plasticity without erasing memory

Periodic fixed-setpoint homeostasis did not stabilize the saturated middle layers at the tested gains. Additive threshold offsets were also conceptually wrong for preserving learned relative strengths: they can erase the history that made one connection weak and another strong. Multiplicative scaling preserves ratios, but a fixed activity target remained an external control loop with little measured benefit.

Neuron-shared BCM-like state produced the stronger result. It stores one recent activity estimate and one slower reference per postsynaptic neuron. Moving those two windows onto every connection increased memory and compute, weakened aggregate regulation, and degraded prediction. The active rule uses the neuron-owned ratio only to regulate AIS-threshold plasticity; dendritic weights, biases, PI state, eligibility, and correction remain per connection.

The rule does not rescue dead neurons by design. The current hypothesis is that persistently silent neurons represent unused capacity and may eventually be pruned. That simplification is acceptable for the toy model, but it is not a claim that biological homeostasis permits irreversible neuronal death.

### Correction-gated AIS homeostasis improves depth stability

A matched two-dot ablation used peak side 50, 2% trunk connectivity, 16% output connectivity, weight rate 0.1, seed 3, and the same training stream. The dendritic control reached `51.5%` at depth two and `44.0%` at depth three after 100,000 observations; a depth-four control reached `6.2%` at 50,000.

Correction-gated AIS homeostasis reached:

- at 50,000 observations: depth two `49.9%`, depth three `41.4%`, and depth four `23.9%`;
- at 100,000: depth two `54.1%`, depth three `50.4%`, and depth four `35.7%`;
- at 150,000: depth two `56.1%`, depth three `54.3%`, and depth four `41.5%`.

Depth three therefore finished only 1.8 points behind depth two at 150,000, while depth four continued improving. This does not establish equal asymptotic ceilings, but it shows that the earlier depth penalty was not simply an unavoidable consequence of adding layers. The corresponding count scores at 150,000 were `93.9%`, `96.7%`, and `95.9%`; velocity remained `0%`.

The fast/slow activity implementation was also ablated at depth three using parallel EMAs of the same squared output. At 50,000 observations, slow gains of `0.00005`, `0.000091`, and `0.0002` reached `40.8%`, `40.5%`, and `40.6%` respectively; the matched cascaded-EMA run reached `40.8%`. The simpler parallel form therefore preserved prediction in this screen. The slow gain materially changed final-layer activity (`38.5%`, `42.3%`, and `48.4%`) even though accuracy was tied.

Replacing the instantaneous multiplier with stored additive neuron gains made dendritic coupling testable. On the harder default 2–6-dot, speed-three task, depth three with side 41 collapsed to `-1.4%` by 30,000 observations when dendritic gains remained fixed. Sharing the neuron gains with dendritic bias and weight plasticity reached `22.8%`, `25.7%`, and `28.3%` with relative gain floors of `0`, `0.1`, and `0.25`. A zero floor allowed most deep-layer gains to become zero and permanently stop plasticity.

The gain-adaptation rate then exposed a task-dependent trade-off. With the `0.25` floor, rates `0.000091`, `0.00005`, and `0.00002` reached `28.3%`, `29.8%`, and `30.7%` on the hard task at 30,000 observations. On the simpler two-dot task they reached `38.4%`, `39.8%`, and `42.8%` at 50,000. Disabling dendritic coupling reached `49.6%` on the simple task but collapsed on the hard task. This mechanism prevented collapse, but firing activity is not a direct measure of whether dendritic task correction is too weak or oscillatory. It also slowed the simple task substantially. Activity-driven dendritic gain adaptation and its switch were therefore removed from the active model and preserved in [Alternative designs](ALTERNATIVE_DESIGNS.md). Activity history still regulates only AIS plasticity.

A later matched sweep exposed an important confound in the collapse result: the old fixed-gain run had extremely sparse output fan-in. With output connectivity raised to `0.16`, fixed weight gains `0.3` and `0.4` remained stable and reached `33.2%` and `33.3%` at 30,000 observations. The conservative `0.1` default was therefore unnecessarily slow.

Correction-persistence adaptation was then tested from the faster `0.4` base gain. Adaptation rates `0.0001`, `0.0003`, and `0.001` reached `33.9%`, `35.1%`, and `35.2%`. The `0.001` run drove the deepest two median gains to their `0.25×` floor and had weaker rollout gain (`34.8%`) than `0.0003` (`36.0%`). The active multi-dot defaults are therefore weight gain `0.4`, correction-persistence rate `0.0003`, and output connectivity `0.16`. This controller cost about 13% throughput in the matched concurrent screen; it is optional in the reusable predictor.

Two nearby mechanisms were informative but were not retained. A separate task-error AIS PID plus learned neuron gain left depth-three prediction essentially tied with control (`43.8%` versus `44.0%` at 100,000) while adding state and compute. Updating AIS threshold continuously from fast/slow activity mismatch degraded depth three to `28.9%` and depth four to `4.7%` at 100,000: the activity ratio is useful as a gain on eligible task correction, not as an independent error accumulated every cycle.

AIS currently adds CPU work because vectorized kernels still evaluate every physical edge even when its source output is zero. Semantic eligibility skips learning updates and upstream correction, but it does not skip tensor operations. Compute recovery requires physical pruning or an execution backend that can efficiently omit inactive-source edges.

### Saturation and anti-windup bound parameters, not the whole network

Long runs exposed a small tail of rapidly growing weights even when most connections remained modest. Capping weight at `1.0` and discarding outward updates at saturation prevents unbounded synaptic efficacy. Bounding the PI integral and decaying it every cycle prevents integral windup.

These protections made higher learning-rate experiments finite, but did not make larger rates monotonically better. With high local fan-in, excessive weight rate drove later layers quiet and reduced prediction. The lesson is that saturation is a safety boundary, not a substitute for learning-rate selection or aggregate activity regulation.

### Inhibition must be learned in the same graph

Hard winner-take-all suppression and broader inhibitory fan-out both appeared biologically tempting but performed poorly. An external winner mask made the forward operator discontinuous in a way the correction rule did not represent. Broad inhibitory fan-out gave each inhibitory source many additional and potentially conflicting local correction requests without resolving middle layer saturation.

The active abstraction keeps fixed excitatory or inhibitory output sign and learns each connection's efficacy and threshold through the same graph. Initialization balances sampled excitatory and inhibitory contribution. This does not establish the correct cerebellar inhibitory ratio or fan-out; it only rules out the tested forms of indiscriminate extra inhibition.

Replacing the earlier explicit `TemporalDifferenceLayer` with the Layer 0 opponent inhibitory feedback loop and multi-frame scene calibration confirmed that the first hidden layer learns to be functionally equivalent through ordinary local plasticity. On the 40,000-observation two-dot benchmark (`--minimum-dots 2 --maximum-dots 2 --maximum-speed 1 --fixed-intensity --boundary-mode reflect --fixed-velocities --disallow-overlaps`), the learned inhibitory feedback loop matched the removed temporal-difference operator within sampling noise (`74.2%` versus `74.5%` peak progress-probe granule score, `68.1%` versus `68.8%` 32-clip held-out granule score, `86.5%` versus `87.1%` Purkinje accuracy, `91.6%` versus `92.2%` count accuracy, `0.718` versus `0.768` bounce target MAE, and `3.6% / 30.6%` versus `3.6% / 30.8%` hidden activity).

### Pruning is useful after specialization, destructive before it

Early inactive-edge pruning caused downstream activity to collapse before features could mature. Long-history pruning can remove never-used edges with little immediate metric loss, but unconditional activation frequency is a poor criterion for sparse inputs: a useful edge cannot activate when its source is absent. Future pruning should measure activity conditional on source opportunity and should not be confused with the BCM plasticity mechanism.

Pruning also exposed a state-identity requirement. Rebuilding edge arrays once reset surviving PI traces and damaged learning. Connection-local memory must follow the surviving physical connection through compaction.

### Width, depth, and conventional baselines answer different questions

Wider models generally expose more candidate features and improve early granule learning, at substantial CPU cost. Deeper models converge more slowly and previously failed through unstable credit propagation. Their newer stable trajectories justify longer experiments, but do not yet show that depth is more sample-efficient than width.

The supervised ConvLSTM baseline learns the embedding much faster with backpropagation and convolutional weight sharing. It solves a different optimization problem, has a different inductive bias, and receives direct labels on every transition. It is useful context but is not the central test of the hypothesis. Notably, it also failed to learn velocity in the current benchmark, so velocity is not yet evidence against the local rule specifically. The decisive comparisons for Backout Backprop are controlled ablations of its own mechanisms.

### Physion remains part of the research program

Physion is not a discarded task. It tests whether mechanisms found on moving dots survive richer object appearance, occlusion, contact, and camera structure. Current Physion results are preliminary, so moving dots remain the mechanism-discovery environment. The intended progression is to lock down a stable local rule on controlled motion, then test frozen and task-adapted predictive trunks on Physion without feeding simulator metadata into the predictive path.

### Outcome-driven dopamine `Kp` replaces cosine-similarity persistence (`V53a`)

Earlier experiments adapted per-neuron proportional gains $(K_{P,w,j}, K_{P,b,j})$ via correction-persistence cosine similarity $p_j[t]$ between incoming corrections $c_{ij}[t]$ and their leaky integral histories $I_{ij}[t-1]$ (an engineering control heuristic). On 15k Pong (`V53a`), turning off cosine similarity (`correction_gain_adaptation_rate = 0.0`), removing dead per-synapse rollback `anchor_*` dicts, and modulating $K_{P,j}$ purely from outcome surprise—shrinking $K_{P,j}$ to crystallize on sudden moving-pixel accuracy gains (vision) or hits (motor), and growing $K_{P,j}$ to unfreeze on accuracy drops or miss severity—improved `IntMSE` (`+46.1%` vs `+42.3%` `V51a`), sharpened `|IntErr|` (`2.42` vs `2.79`), preserved balanced `36/21/43%` actions, and ran **38% faster** (`179s` vs `288s`) by eliminating per-step cosine-similarity scatter overhead.

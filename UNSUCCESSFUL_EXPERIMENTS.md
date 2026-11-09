# Unsuccessful and inconclusive experiments

This file records ideas that were implemented and measured but are not part of the current proposed learning rule. Keeping the negative results prevents us from quietly repeating failed experiments or presenting abandoned mechanisms as active design.

## Exponential same-sign correction gain

The first adaptive bias rule stored the sign and length $s_{ij}$ of each connection's current correction streak. Its correction rate doubled after every two consecutive nonzero corrections with the same sign, up to a cap:

$$
\eta_{b,ij}
=
\min\left(
\eta_{b,\max},
\eta_{b,0}\,2^{\lfloor s_{ij}/2\rfloor}
\right),
\qquad
b_{ij}\leftarrow b_{ij}-\eta_{b,ij}c_{ij}.
$$

On the residual-state moving-dot experiment, an initial rate of `0.0015` capped at `0.005` reached `39.8%` one-step accuracy after 10,000 observations and `96.5%` after 100,000. It learned, but the mechanism was needlessly abrupt: two nearly identical correction histories could produce rates differing by a factor of two, an opposite correction erased all memory, and the hard cap—not the rule itself—prevented exponential growth.

The active experiment replaces this with bounded proportional-integral correction. Its memory grows and unwinds gradually. This is a change to a more controlled update rule, not evidence that every form of adaptive correction is harmful.

## Temporal residual state in every hidden layer

An attempted current-frame-only architecture made every hidden stage remember its previous raw activation and expose

$$
h[k]=u[k]+\gamma\left(u[k]-u[k-1]\right).
$$

With $\gamma=1$, this is $2u[k]-u[k-1]$. It was not equivalent to supplying current and previous frames independently: it reused the same weights for both times, fixed their coefficients to $2$ and $-1$, subtracted after the nonlinear connection gates, and repeated the temporal transformation at every hidden depth. Correction updated the current active path but did not assign credit through the stored old state.

With PI correction, the one-hidden-layer model reached `54.1%` one-step accuracy after 10,000 observations in the deterministic seed and `98.0%` after 100,000. Across five seeds at 10,000 observations, PI reached `46.72%` mean one-step accuracy versus `33.24%` for proportional-only correction. PI helped this architecture, but restoring a separate one-frame input delay reached `80.0%` across five seeds at the same checkpoint.

The all-hidden residual mechanism was removed. Ordinary hidden neurons are now stateless, while current and delayed frames have independent first-layer connections. Stateful NMDA-inspired memory neurons remain a separate future experiment rather than an implicit property of every hidden neuron.

## Separate positive and negative output targets

The signed frame delta is represented as the difference of two nonnegative output channels. Inspection of a visible ghost prediction found large values in both channels: at one false pixel, the positive channel produced `0.522`, the negative channel produced `0.304`, and their imperfect cancellation left a visible prediction of `0.218`.

Training each channel directly toward

$$
y^+=\max(\Delta x,0), \qquad y^-=\max(-\Delta x,0)
$$

removed that ambiguity but collapsed learning. After 10,000 observations, one-step accuracy fell from `80.1%` to `0.6%`, MSE rose from `0.01829` to `0.03344`, and rollout fell below persistence. Using separate targets only for the output layer while retaining signed-error feedback for the hidden layer recovered just `15.4%` one-step accuracy. The 70 mostly-zero output targets overwhelmed the two moving-pixel targets and suppressed useful output activity.

A weaker common-mode penalty,

$$
c_{\mathrm{out}}=[e,-e]-\lambda[y^+,y^-],
$$

was also tested. At $\lambda=0.003$, it reduced the inspected ghost from `0.218` to `0.158`. Across five seeds, mean one-step accuracy increased from `80.0%` to `81.3%` and MSE improved slightly from `0.018335` to `0.018281`, but rollout fell from `17.1%` to `15.5%`. This was not a clear overall improvement, so the optional mechanism was removed from the active code.

## Hard-step connections

A discontinuous connection was tested as

$$
q_i(x_i)=x_iw_i\,\mathbf{1}[x_iw_i-b_i>0].
$$

Across five seeds after 10,000 observations, the dense hard-step model reached `54.2%` mean one-step accuracy, `10.9%` rollout, and `0.02277` MSE. Its dense ReLU control reached `80.8%`, `17.3%`, and `0.01839`. Pruning reduced the hard-step model from 6,912 to about 1,549 edges but lowered one-step accuracy to `48.1%`.

No safe step-neuron merges appeared even with permissive similarity and reconstruction thresholds. The mechanism was both worse and substantially more complicated than ReLU, while a memoryless step is not a realistic spiking neuron. Step support and its special merge implementation were therefore removed from the active code. A future spiking experiment should model time, threshold crossing, and refractory state explicitly rather than reintroducing this simplified switch.

## Hard local winner inhibition

A basket-cell-inspired approximation made every hidden neuron advertise its
candidate activation, then emit only if it ranked among the strongest neurons
within a one-dimensional radius-four neighborhood. Physical pruning was
disabled so that losing the local contest could not delete a neuron or its
outgoing edges.

The matched control used 50% Gaussian structural connectivity, 6% fixed-sign
inhibitory neurons, and no pruning. It reached `77.3%` one-step accuracy,
`16.6%` rollout, and `0.018338` MSE after 10,000 observations. Keeping only
the strongest local candidate collapsed to `0%`, `7.0%`, and `0.047935`.
Allowing two, three, and four winners reached only `1.0%`, `3.7%`, and `7.8%`
one-step accuracy respectively.

Hard winner suppression reduced active edge fractions so sharply that useful
paths could not carry correction before specialization emerged. More
fundamentally, the suppression operator was outside the graph understood by
reverse replay. A neuron's output depended discontinuously on the relative
ordering of all neighboring candidates, while backward correction assumed
that each desired neuron state could be assigned through its own recorded
incoming edges. It neither predicted winner-mask changes nor corrected losing
neurons so they could become winners. Feedforward competition and backward
targets were therefore inconsistent.

The optional implementation was removed. This result rejects immediate hard
top-$k$ suppression, not local inhibition generally. Explicit inhibitory
neurons remain compatible because their signed effects are represented in the
same connection graph used by forward and reverse propagation. Subtractive
inhibition, homeostatic activity targets, gradual sparsity schedules, or
inhibition added only after a warm-up period are materially different
hypotheses. Regulation confined to a separate task readout is also a
different hypothesis: it does not change the predictive state that inverse
replay must reconstruct.

## Reinforcing successful paths

The motivation was to stabilize connections that participated in correct predictions. A stationary target should not earn reward merely because predicting no change was easy, so the first rule rewarded only meaningful target changes:

$$
r =
\mathbb{1}\left[|\Delta x_{\text{target}}| > \delta\right]
\max\left(0, 1 - \frac{|e|}{\epsilon}\right)
$$

Positive-only reward lowered connection bias:

$$
b_{ij} \leftarrow \max\left(0,\ b_{ij} - \eta_r r_{ij}\right)
$$

This has a structural problem: every frequently active connection eventually becomes easier to activate, including passengers that did not cause the successful prediction. It also continues opening connections near convergence, when mean signed correction approaches zero.

A centered variant recorded neuron $j$'s mean meaningful reward $\bar r_j$ during a window of $K$ correction sweeps:

$$
A_{ij} =
\sum_{k:\,i \rightarrow j\ \text{active}}
\left(r_j[k] - \bar r_j\right)
$$

It then applied:

$$
b_{ij} \leftarrow \max\left(0,\ b_{ij} - \eta_r A_{ij}\right)
$$

Across five seeds after 10,000 continuous moving-dot observations:

- no reinforcement reached `74.7%` one-step and `15.9%` rollout accuracy;
- positive-only reinforcement at $10^{-4}$ reached `73.9%` and `15.8%`; and
- centered reinforcement at $10^{-4}$ every 1,000 observations reached `75.0%` and `15.4%`.

The centered rule's `0.3` percentage-point one-step gain was inconsistent across checkpoints, rollout became slightly worse, and rates of $3\times10^{-4}$ or greater degraded both metrics. Reinforcement remains implemented for reproducibility but is disabled by default.

## Signed pruning votes

The experiment recorded a non-forward score for each active connection. Positive aggregate correction incremented the score and negative aggregate correction decremented it. The score affected only pruning, not prediction.

This did not measure usefulness. Negative correction often means that a useful connection currently contributes too much, not that the connection should be removed.

Across five seeds with pruning every 1,000 observations:

- thresholds of `-50` and `-25` destroyed learning;
- a `-100` threshold reduced one-step accuracy from `72.2%` to `50.1%`; and
- a `-200` threshold removed only `1.4` scored connections on average and added no useful compression.

Signed-score pruning remains optional in the experiment code but is disabled by default.

## Bottlenecks inside the predictive path

Several experiments inserted a compressed microcolumn layer between every
pair of ordinary predictive hidden layers. The original parameter-free
version emitted each local pool's maximum activation plus 0.3 times its
normalized losing activity. Adjacent pools were represented first by explicit
bridge outputs and later by overlapping candidate windows. Reverse rules
included independent sensitivity requests, a joint minimum-norm
pseudoinverse, additive contribution credit, and fixed-leakage gain inversion.

The variants all failed on the continuous moving-dot task after 10,000
observations:

- the initial fixed 10% bottleneck reached `0.2%` one-step accuracy and
  `0.052337` MSE;
- explicit bridge outputs reached `0.0%` and `0.055415` in `68.49 s`;
- overlapping windows improved only to `4.5%` and `0.041068`;
- the pseudoinverse briefly reached `4.7%` while MSE spiked to `0.277586`,
  then collapsed;
- additive contribution replay reached `0.0%` and `0.050301`; and
- fixed-gain replay at width 300 and 20% locality reached `0.0%` and
  `0.049747`.

The max/leak mechanism made forward competition and reverse credit depend on
different abstractions. In particular, reverse replay did not reliably
predict changes to the winning input, and attempts to solve overlapping pools
jointly inverted a different objective from the additive paths used forward.

Replacing the fixed operator with an ordinary learned sparse layer removed
that mismatch but did not rescue the architecture. At width 300 and 20%
locality, learned bottlenecks reached `0.2%` one-step accuracy, `7.0%` rollout,
and `0.048481` MSE, retaining 8,559 of 12,780 learned edges in `7.61 s`.
Although residual MSE improved, position convergence did not emerge.

The learned version was not a pruning mechanism: it was simply extra
predictive depth and compression, and its additional correction work was not
justified by the result. The active direction therefore keeps the predictive
trunk sparse without alternating bottlenecks. Basket/Purkinje-inspired
regulation will instead be tested through side taps that do not interrupt the
predictive path but can send sparse labeled correction into it. That is a new
experiment, not a reinterpretation of these failed predictive-path results.

## Connection-pair merging

The first merging rule compared historical contributions from pairs of connections entering the same neuron. Pairs needed at least `95%` cosine similarity, and a fitted survivor needed relative reconstruction error no greater than `10%`.

It found only `7.2` merge opportunities on average across five seeds and 10,000 observations. Final connection presence and prediction quality were effectively unchanged. Exact duplicate connections merge correctly, but the small model contains few safely interchangeable connection pairs.

An initial whole-neuron rule used symmetric Jaccard similarity. That was also the wrong geometry: a removable neuron's behavior may be a subset of a more general survivor. The current experiment uses directional incoming and outgoing containment, conditional output proportionality, and exhaustive reconstruction through the survivor.

## Exact co-firing neuron collapse

An intentionally aggressive Physion probe trained a fresh width-2,000 model
on each short clip, recorded each hidden neuron's binary firing mask over a
complete sweep, removed sweep-silent neurons, and collapsed same-sign neurons
with exactly equal masks. Matching connection weights were added and their
biases were averaged in proportion to their original weights. The experiment
is reproducible with
`python -m experiments.video.clip_sweep_compression`.

The premise failed in two distinct ways. Across three clips, every hidden
neuron fired at least once; mean simultaneous activity was 1,816–1,892 of
2,000 neurons per frame. Sparse edge gates therefore did not imply sparse
neuron outputs, and activity pruning removed no neurons. Exact binary masks
still identified 126–246 collapses, mostly among neurons active on nearly
every frame, but those masks concealed large activation-magnitude differences.

The additive fold was immediately destructive. On the three source clips,
one-step MSE changed from `0.00000880` to `0.006263`,
`0.00001047` to `0.002995`, and `0.00000417` to `0.000497`.
Adding incoming weights already increases the survivor's activation; adding
outgoing weights again compounds that gain. Exact co-firing is therefore a
Hebbian association signal, not evidence that two ReLU neurons are
interchangeable. Any future folding rule must model activation magnitude and
outgoing behavior or enforce reconstruction tolerance.

## Input-to-output shortcuts

An optional direct input-to-output ReLU path was tested as a possible source of additional nonlinearity. It improved eight-step rollout but substantially damaged clean one-step position accuracy. Across five seeds at 192 hidden neurons, rollout increased from `21.3%` to `26.6%`, while one-step accuracy fell from `98.2%` to `75.3%`. Similar behavior appeared at widths 48 and 96.

The shortcut added nonlinear basis terms, but it did not provide sigmoid-like bounding or sharpening. It also added 5,184 connections and forced the direct and hidden paths to learn from the same correction rate. The implementation was removed rather than retained as part of the main architecture.

## Dense positive recurrence

An output-to-hidden recurrent layer fed the 72 output channels back after one time-step delay. The delayed value was the output actually experienced on the preceding frame, and recurrent connections received the matching stored input and local hidden correction without backpropagation through time.

Across five seeds at 48 hidden neurons and 10,000 observations, fixed random recurrence collapsed to `0%` one-step accuracy and persistence-level rollout. Locally updated recurrence reached `72.7%` warm one-step accuracy and `16.0%` rollout, compared with `77.4%` and `16.1%` for the non-recurrent control. Pruning recurrent paths every 250 observations removed all 3,456 learned recurrent edges and recovered to `75.0%` and `15.8%`.

The current ReLU connection can only add nonnegative activity. Dense recurrent loops therefore amplify the hidden state rather than providing stabilizing inhibition. Learning suppresses the recurrent path, while fixed recurrence can overwhelm the output gates. The implementation was removed. Sparse feed-forward longitudinal broadcasters remain a separate hypothesis.

## Concentrated longitudinal broadcasters

A three-hidden-layer model tested whether a small population with high feed-forward fanout carries correction and useful features across depth. Four of 48 first-layer neurons received 480 total long edges to the third hidden layer and output. An equal-budget control distributed exactly 480 long edges randomly across all 48 first-layer neurons.

Across five seeds after 10,000 observations, the adjacent-only model reached `2.0%` one-step accuracy, uniformly distributed long edges reached `39.8%`, and concentrated broadcasters reached only `5.5%`. Their eight-step rollout scores were `6.9%`, `10.5%`, and `6.5%`. Pruning broadcaster edges every 250 observations retained 207 of 480 edges on average but reduced one-step accuracy to `4.5%`.

Long-range paths help this deep local learner, but concentrating them in four neurons is much worse than spreading the same edge budget. Four random features cannot carry enough position-specific information for the moving-dot task. The adjacent-only failure also shows that the mean active-path correction does not assign useful credit through three hidden layers. The broadcaster implementation was removed from the cleaned deep experiment.

## Active-fan-in normalization and hidden homeostasis

An intermediate deep model divided each neuron output by its currently active
fan-in and adjusted every hidden connection bias toward `10%` conditional
activity. Fan-in normalization fixed the immediate scale explosion: initial
hidden means stayed near `0.120`, `0.126`, and `0.132`, and initial MSE fell
from `4.93` under identical unnormalized parameters to `0.0556`.

The homeostatic target then compounded through depth. After 10,000
observations, edge activity fell to `0.3%`, `0%`, and `0%` across the hidden
stack, hidden means approached zero, and accuracy remained `0%`. Keeping a
fixed fraction of available signals independently at every layer behaves
roughly like multiplying that fraction through the path. Both active-fan-in
normalization and this homeostatic rule were removed rather than mixed into
the tied-reverse experiment.

## Apparent convergence gain from shuffled transitions

An early moving-dot version sampled an independent three-frame transition for every update. In that setup, periodic pruning improved mean one-step accuracy from `70.0%` to `72.6%`.

The samples were valid transitions but not continuous video. After training was corrected to use overlapping transitions from ten-frame trajectories, the convergence advantage disappeared. Inactive-edge pruning still compressed the network, but the earlier acceleration should not be treated as evidence.

## Wide depth-three same-camera prediction

A width-4,000, three-hidden-layer model trained for 100,000 observations on
sixteen `all_bowls` clips and evaluated on four held-out `all_bowls` clips.
This controlled camera placement while retaining separate videos. Slow
per-neuron homeostasis used stochastic initialization setpoints and ran only at
the 1,000-observation pruning cadence.

The model converged to persistence rather than useful motion prediction:
persistence gain was approximately `0.0%`, motion precision/recall/F1 were
`6.2%`/`0.1%`/`0.2%`, and eight-step rollout MSE was `0.000124` versus
`0.000120` for persistence. The final two predictive hidden layers were only
about `10.9%` active, while the first two remained about `79%` active.

Depth four was not run. Additional depth is not justified until depth three
avoids the near-zero residual solution; the next experiment must address the
motion-imbalance objective or correction routing rather than add capacity.

## Broader or weight-only inhibitory initialization

The depth-three multi-dot model saturates its middle hidden layer. Two
Golgi-inspired initialization changes tested whether stronger structural
inhibition prevents that saturation while retaining `10%` inhibitory neurons.

Increasing inhibitory outgoing fan-out to `2×`, `4×`, and `8×` reduced the
3,000-observation granule score from `3.9%` at `1×` to `2.4%`, `0.9%`, and
`1.0%`. Middle-layer activity still reached `99–100%`. Every additional
outgoing edge also received its own local correction, increasing contradictory
pressure on each inhibitory source.

Scaling inhibitory weights alone from stochastic probes opened gates as well
as increasing active contribution. It selected approximately `2.3×` weights,
but after 5,000 observations middle-layer activity reached `99.9%`, granule
score fell from `5.2%` to `3.7%`, and Purkinje accuracy fell from `79.1%` to
`77.5%`. The active model therefore retains equal topology by sign and scales
inhibitory weights and biases together, preserving gate probability while
balancing sampled contribution magnitude.

## Unnormalized downstream-correction sum

The active rule combines corrections arriving at a hidden neuron using a
recorded-contribution-weighted average. A tested variant removed the
denominator and used

$$
C_i=\sum_j q_{ij}c_j.
$$

This mirrors the existence of multiple forward paths, but each $q_{ij}$
already contains activation and edge-gain magnitude. The unnormalized rule
therefore scaled correction by both active fan-out and total outgoing
contribution.

On the ordinary moving-dot task, width 200 and depth two were trained for
10,000 observations across five matched seeds. The normalized rule reached
`98.9%` mean one-step position accuracy, `0.009991` MSE, and `21.7%`
eight-step rollout accuracy. The summed rule reached only `4.1%`, `0.044209`,
and `7.4%`, respectively. Persistence rollout is approximately `7%`.

The unnormalized variant was removed. Positive and negative corrections still
cancel in the numerator of the retained weighted average; normalization keeps
the correction in the scale of one downstream request as active fan-out and
edge contribution change.

A follow-up repeated the comparison after adding the fixed final spatial pool.
At width 200, depth two, and seed 3, the normalized baseline reached `22.7%`
one-step accuracy. Multiplying the summed correction by the `0.05` local
connectivity fraction reached `0%`. Instead leaving summed bias correction
unscaled while reducing hidden weight updates to `0.05×` also reached `0%`;
joint hidden bias scales of `0.2×` and `0.05×` did not recover learning.
Fixed summed-correction scales from `0.5×` through `10×` peaked at `1.8%`.
The failure is therefore not explained only by an oversized weight update:
the per-observation denominator adapts to changing active contribution in a
way these fixed scales do not.

## Max pooling before the residual output connections

A depth-three variant inserted a 256-source signed max pool between the final
1,024-neuron predictive hidden layer and the learned 512-channel residual
output. Independent eligibility correction gave each pool winner the full
request and smaller active neurons a proportional request.

The bottleneck increased CPU throughput from about `44` to `75` observations
per second, but reduced granule score from `10.2%` to `8.3%` at 20,000
observations and from `12.5%` to about `9.7%` near 28,000 observations.
Final-hidden activity was about `18%`, compared with roughly `34%` without
the pool. The experiment was stopped because the learned hidden-to-output
connections already constitute the final predictive stage; the pool inserted
an additional bottleneck rather than compressing an otherwise unpooled 16×16
granule output. Purkinje-side microcolumn pooling remains part of the model.

## Four predictive hidden layers at reduced width

A matched width-512 comparison tested whether an additional predictive hidden
layer could replace width with depth. Depth three reached `4.8%` granule score
at 6,000 observations and `7.6%` at 10,000. Depth four reached only `1.9%` at
6,000, while its third hidden stage rose to `99.8%` activity; the model
produced NaN task outputs shortly after 7,000 observations.

The width-512 depth-three control initially learned faster than the earlier
width-1,024 depth-three trajectory, peaking at `18.4%` near 39,000
observations, but it also produced NaN task outputs after 40,000. Insufficient
width therefore does not explain the early depth-four failure. Both outcomes
expose unstable correction propagation or activation saturation with depth;
neither configuration should be retried by widening alone.

## Per-connection BCM activity windows

One ablation moved the fast activity average and slower sliding threshold from
each target neuron onto every physical incoming connection. The connection's
own squared contribution drove a multiplier shared by its weight update and
bias proportional correction.

The mechanism remained finite, but the matched depth-three, peak-side-42 run
fell from `29.7%` to `22.7%` final granule gain and from `31.2%` to `23.7%`
rollout gain at 50,000 observations. The final two hidden activity rates rose
from roughly `58%/50%` to `69%/65%`. It also replaced two state values per
neuron with two values per edge.

The ablation removed the shared postsynaptic activity signal that constrained
aggregate incoming activity. It was also less faithful to canonical BCM,
whose sliding threshold is based on time-averaged postsynaptic activity.
Connection-specific weights, biases, PI traces, corrections, and eligibility
remain in the active model; only the BCM activity windows returned to the
target neuron.

## Ground-truth motion-salient correction

This experiment multiplied correction at pixels whose true residual was
nonzero:

$$
e'_p =
\begin{cases}
\gamma e_p, & \Delta x_p \ne 0,\\
e_p, & \Delta x_p = 0,
\end{cases}
$$

where $e_p$ was pixel $p$'s ordinary residual error, $\Delta x_p$ was its
ground-truth change, and $\gamma$ was the salience multiplier. Separate modes
applied the amplified signal to the output correction, hidden credit, or both.
It affected training only and added no inference input.

Amplifying both output and hidden paths increased quiet-region noise and made
autoregressive rollout unstable. In representative 50,000-observation runs,
`2×` salience reached `38.0%` granule gain and `15.7%` rollout gain, while
`4×` deteriorated to `15.3%` granule gain and `-250.1%` rollout gain.
Output-only amplification was less damaging and sometimes slightly improved
one-step prediction, but it did not produce a reliable overall gain; hidden-only
amplification was worse.

The mechanism was removed rather than retained as configuration. It used
ground-truth changed pixels as an externally supplied region of interest and
globally altered correction magnitude without learning an object-centered
representation. A future ROI or attention experiment should create its own
region from model activity and expose that representation through the graph,
not reintroduce this target-derived multiplier.

## Separate AIS PID and learned neuron gain

An AIS experiment gave every neuron a separate proportional-integral-
derivative threshold controller and a learned output gain. For neuron $j$,
the threshold used its task correction and the output gain used the product of
correction and recorded activation. Here $j$ identifies the neuron, the
threshold determines whole-neuron firing eligibility, and the gain scales its
nonnegative firing-rate output.

In the matched depth-three two-dot run, the mechanism reached `43.8%` at
100,000 observations versus `44.0%` for dendritic control. Rollout improved
from `23.8%` to `33.2%`, but the extra controller gains, integral and
derivative state, learned output gain, and saturation limits were not justified
by the one-step result. The active design retains a fixed neuron gain and
reuses the existing proportional bias gain for the AIS threshold.

## Continuous activity-error AIS control

A second interpretation treated the difference between fast and slow
postsynaptic activity windows as an independent AIS error every cycle. This
made threshold state accumulate persistent activity mismatch even when no
eligible task correction traversed the neuron. At 100,000 observations,
depth-three prediction fell to `28.9%` and depth four to `4.7%`.

The result does not reject neuron-owned activity history. The active mechanism
uses the fast/slow ratio as a bounded multiplier on correction-gated threshold
plasticity. It rejects only using activity mismatch itself as a continuously
integrated task-independent actuator.

## Diffuse Purkinje embedding feedback into granule cells

A position-aware task embedding was delayed by one cycle and projected
globally into the first granule map. This was a deliberately coarse model of
external contextual feedback, not a claim that Purkinje cells directly
innervate granule cells. The hypothesis was that previous object position and
velocity could preserve dot identity.

Without feedback, the matched side-50 model reached `76.7%` granule score,
`83.0%` Purkinje-like accuracy, `98.1%` count accuracy, and `11.0%` hidden
activity after 20,000 observations. A 0.2% projection preserved the granule
score and raised Purkinje-like accuracy to `84.1%`, but reduced count accuracy
to `93.1%` and left velocity at `0%`.

A 2% projection degraded the working predictor: bounded feedback produced
`72.6%` granule score and `21.9%` hidden activity. Recurrent biases were then
initialized from random 85th–95th percentiles of open-loop predicted
embeddings. This correctly produced `10.1%` initial edge activity and only
`0.04` mean active recurrent fan-in, but the final result remained `72.3%`
granule score, `21.9%` hidden activity, and `0%` velocity. Continuous velocity
MAE was `0.751`, indistinguishable from the zero predictor's `0.750`.

A calibrated 20% saturation run reached only `12.0%` granule score and `45.6%`
hidden activity at 5,000 observations and was terminated. Direct diffuse
feedback was removed. The experiment indicates that context should select
which spatial evidence enters persistent object slots rather than perturbing
the granule predictor globally. A recurrent attention or object-file pathway
remains a separate design.

## Related references

- Evci, U. et al. (2020). [Rigging the Lottery: Making All Tickets
  Winners](https://proceedings.mlr.press/v119/evci20a.html).
- Tadros, T. et al. (2022). [Sleep-Like Unsupervised Replay Reduces
  Catastrophic Forgetting](https://www.nature.com/articles/s41467-022-34938-7).
- Hsieh, J.-T. et al. (2018). [Learning to Decompose and Disentangle
  Representations for Video Prediction](https://arxiv.org/abs/1806.04166).
- Karl, M. et al. (2019). [On the Difficulty of Learning and Predicting the
  Long-Term Dynamics of Bouncing Objects](https://arxiv.org/abs/1907.13494).
- Neftci, E. O., Mostafa, H. & Zenke, F. (2019). [Surrogate Gradient Learning
  in Spiking Neural Networks](https://arxiv.org/abs/1901.09948).

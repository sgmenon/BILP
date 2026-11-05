# Alternative designs

This file preserves mechanisms that produced useful results but were removed
from the active model because a simpler design offered a better engineering
trade-off. These are not failed experiments; they remain candidates if later
tasks expose limitations in the current architecture.

## Ranked negative-feedback tolerance

The dense deep model once gave every active edge a competition score

$$
r_{ij}=s_i d_j q_{ij}
$$

where $s_i$ was the source neuron's fixed outgoing sign, $d_j$ was the desired
change in the receiving neuron, and $q_{ij}$ was the edge's recorded
contribution. Each edge retained a PI history of this score. For every target
neuron, the least-bad $N$ currently negative edges received ordinary
correction while all worse-ranked edges received a stronger bias penalty.
Thus $N$ was a tolerance for poorly scoring active inputs rather than a hard
fan-in limit.

The mechanism produced real gains. In one two-hidden-layer seed after 10,000
observations, $N=0$ reached `2.7%` position accuracy, $N=3$ reached `55.9%`,
$N=6$ reached `66.8%`, $N=8$ reached `63.1%`, $N=10$ reached `60.0%`, and
$N=96$—effectively no severe ranking penalty—reached `40.8%`. The $N=6$
model reached `10.5%` eight-step rollout and `0.021179` MSE while retaining
13,566 of its original 17,856 connections.

The experiment also gave inhibitory neurons a separate tolerance. With
$N_E=6$ and 10% fixed-sign inhibitory neurons, $N_I=6$ reached `64.6%`
one-step accuracy, `14.1%` rollout, and `0.020782` MSE. Raising $N_I$ to 24
made inhibitory neurons more connected but reduced performance to `60.9%`,
`10.4%`, and `0.022020`.

With equal $N_E=N_I=6$, an inhibitory-percentage sweep produced
metric-dependent optima in the same seed: 5% inhibition gave the best
one-step accuracy (`72.1%`), 10% gave the best rollout (`14.1%`), and 2.5%
gave the lowest MSE (`0.019217`). At 30%, performance fell to `54.5%`
one-step and `9.4%` rollout. Because the competition mechanism has now been
removed, these values do not establish the useful inhibitory percentage for
the active structurally local model.

The active model removes this mechanism for three reasons:

1. Ranking negative edges independently for every target adds sorting and
   Python-loop overhead to each correction pass.
2. It stores a second PI scalar for every edge in addition to ordinary bias PI
   state.
3. A fixed Gaussian structural prior performs slightly better without
   dynamically ranking dendrites. At 50% initial connectivity it reaches
   `67.6%` one-step accuracy, `16.4%` rollout, and `0.019925` MSE while
   retaining 7,661 connections. With the ranking code and second PI trace
   physically removed, an isolated run takes 4.77 seconds. The dense $N=6$
   model takes 48.8 seconds and retains 13,566.

The ranked rule also has a weaker biological interpretation than local
structure and activity-dependent plasticity: a neuron must compare and sort
all currently harmful dendrites before updating them. It may still be useful
where fixed locality is inappropriate or a later task benefits substantially
from online competitive rewiring.

## Contribution-weighted inverse replay

The earlier deep correction reconstructed a desired source activation by
approximately inverting each active downstream edge. For recorded contribution
$q_{ij}$ and allocation

$$
\alpha_{ij}=\frac{q_{ij}}{\sum_k q_{kj}},
$$

the edge received a desired contribution and requested

$$
x_{i\leftarrow j}^*=\frac{q_{ij}^*+b_{ij}}{w_{ij}}.
$$

Requests reaching the same source were combined by an allocation-weighted
average. Edges at or below the minimum weight were excluded because they could
not be inverted safely.

This strategy remains useful as a conceptual target-propagation comparison,
but it is not part of the active implementation. Its reconstructed correction
depends on downstream weights that are initially poor, and division by small
weights amplifies noise. In the matched width-512 two-dot experiment,
depth-three inverse replay peaked at `18.4%` granule score and became
non-finite after 40,000 observations. Plasticity replay remained finite,
reached `25.3%`, and no longer required the inverse code path or CLI strategy
switch. On the simpler moving-dot task, both reached `99.4%` at 50,000
observations, with plasticity replay converging more slowly.

The name “inverse replay” describes the implementation: correction traverses
the recorded graph while approximately inverting active forward connections.
It is not a claim that hippocampal reverse replay performs this calculation.
Biological reverse replay remains relevant inspiration for temporally ordered
credit assignment.

## Pacemaker drive

A later experiment may add a small class of tonic or oscillatory source
neurons associated with the Purkinje/readout pathway. Their purpose would be to
prevent complete network silence while fast task correction and slow intrinsic
homeostasis operate at separate timescales.

This is deferred because constant sources are mathematically similar to learned
biases and can create always-on shortcuts. Oscillatory sources can additionally
leak an artificial clock signal. The experiment must keep pacemaker output
small, track its accumulated contribution, and ablate it during evaluation to
show that sensory pathways rather than tonic drive learned the prediction.

## Barlow-style paired-view and ROI learning

A Barlow Twins-inspired side objective could compare representations of two
views that should describe the same object or event. Given a batch-normalized
feature vector \(z^A\) from view A and \(z^B\) from view B, define the
cross-correlation matrix

$$
C_{ab}
=
\frac{1}{N}
\sum_{n=1}^{N}
z^A_{na}z^B_{nb},
$$

where \(N\) is the number of paired observations, \(a\) and \(b\) index feature
dimensions, and \(C_{ab}\) measures agreement between feature \(a\) in view A
and feature \(b\) in view B. The Barlow-style objective makes diagonal entries
approach one and off-diagonal entries approach zero:

$$
L
=
\sum_a (1-C_{aa})^2
+
\lambda
\sum_{a\ne b} C_{ab}^2,
$$

where \(L\) is the paired-view loss and \(\lambda\) controls redundancy
reduction relative to same-feature agreement.

The cross-correlation matrix would be a useful representation diagnostic: its
diagonal shows which features remain stable across views, while off-diagonal
structure shows redundancy or mismatched feature assignment. It is not a
pixel-error visualization and is not directly local in the current sense,
because normalization and correlation aggregate a batch of paired examples.

The most relevant experiment is an ROI pathway rather than aligning arbitrary
consecutive frames. A full-frame pathway and a translated or zoomed crop of
the same object could feed paired Purkinje-like embeddings. Agreement would be
applied only after mapping both views into the same object-centered coordinate
system. Applying invariance directly between consecutive frames risks
discarding displacement and velocity—the exact temporal information the
current model lacks.

This remains an alternative branch until an ROI can be selected at inference
without target-frame leakage. A minimal test should first measure whether
microcolumn features from known matched crops have a stable diagonal
cross-correlation. Only then should a learned salience or zoom layer be added.

## Activity-driven dendritic gain adaptation

One experiment used the neuron-owned fast/slow activity ratio to update stored
bias and weight proportional gains additively. The same relative gain then
controlled AIS threshold correction and every eligible incoming dendrite.
This required no extra dendritic activity window and prevented a high base
weight gain from destroying sparse downstream paths.

On the harder default 2–6-dot task, fixed dendritic gains collapsed to `-1.4%`
at 30,000 observations, while shared activity-driven gains reached `28.3%`
with a `0.25` relative floor. Reducing the additive adaptation rate to
`0.00002` improved that result to `30.7%`. However, on the simpler two-dot
task, fixed gains reached `49.6%` at 50,000 observations while shared gains
reached `42.8%`. Most deep neurons reached the configured gain floor, showing
that the mechanism primarily acted as an automatic learning-rate limiter.

The implementation was removed from the active model because firing activity
does not reveal whether task correction is persistent, too weak, or
oscillatory. A future adaptive dendritic controller should use normalized
correction and PI-integral dynamics instead. This branch remains useful if a
task needs automatic protection from aggressive base gains.

## Related references

- Nøkland, A. (2016). [Direct Feedback Alignment Provides
  Learning](https://proceedings.neurips.cc/paper/2016/hash/d490d7b4576290fa60eb31b5fc9171-Abstract.html).
- Scellier, B. & Bengio, Y. (2017). [Equilibrium
  Propagation](https://doi.org/10.3389/fncom.2017.00024).
- Bellec, G. et al. (2020). [A Solution to the Learning Dilemma for Recurrent
  Networks of Spiking Neurons](https://www.nature.com/articles/s41467-020-17236-y).
- Hinton, G. (2022). [The Forward-Forward
  Algorithm](https://arxiv.org/abs/2212.13345).
- Ba, J. L. et al. (2016). [Using Fast Weights to Attend to the Recent
  Past](https://papers.nips.cc/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html).
- Miconi, T., Stanley, K. & Clune, J. (2018). [Differentiable
  Plasticity](https://proceedings.mlr.press/v80/miconi18a.html).
- Foster, D. J. & Wilson, M. A. (2006). [Reverse Replay of Behavioural
  Sequences in Hippocampal Place
  Cells](https://doi.org/10.1038/nature04587).
- Zbontar, J. et al. (2021). [Barlow Twins: Self-Supervised Learning via
  Redundancy Reduction](https://proceedings.mlr.press/v139/zbontar21a.html).

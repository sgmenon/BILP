# Model deep dives

This document records detailed observations about the edge-activated predictive
trunk. The main [README](README.md) stays focused on the proposed rule,
reproducible commands, and headline evidence. Rejected designs remain in
[Unsuccessful and inconclusive experiments](UNSUCCESSFUL_EXPERIMENTS.md).

## Edge-activated neurons

A classical MLP neuron applies one nonlinearity after weighted summation:

$$
y_j=\sigma\left(\sum_i w_{ij}x_i+b_j\right).
$$

The predictive trunk instead applies a thresholded nonlinearity independently
on every connection before somatic integration:

$$
q_{ij}=\max(0,w_{ij}x_i-b_{ij}),
\qquad
y_j=\max\left(0,\sum_i s_iq_{ij}\right),
$$

where $s_i$ is the fixed excitatory or inhibitory sign of the source neuron.
This is better described as an edge-activated or nonlinear-dendritic network
than as a conventional MLP.

The closest machine-learning precedent is a
[Kolmogorov-Arnold Network](https://arxiv.org/abs/2404.19756), which places
learnable univariate functions on edges and sums them at nodes. KANs use
splines; this model uses one learned ReLU hinge per edge plus an outer ReLU.
The biological abstraction is related to
[Pyramidal Neuron as Two-Layer Neural Network](https://pubmed.ncbi.nlm.nih.gov/12670427/),
where dendritic branches behave as nonlinear subunits summed by the soma, and
to [Tractable Dendritic RNNs](https://proceedings.mlr.press/v162/brenner22a/brenner22a.pdf),
which use sums of trainable ReLU thresholds.

The edge nonlinearity itself is therefore not novel. The experimental
combination is sparse Gaussian topology, fixed-sign inhibition, online local PI
correction, active-path inverse replay, and self-supervised video prediction.

## Sparse edges do not imply sparse neurons

The width-2,000 Physion model activates only about 9.8%–11.3% of stored
connections on an average frame. Nevertheless, 1,816–1,892 hidden neurons
activate per frame, and every neuron activates at least once during a clip.
Each neuron has enough incoming edges that a small active edge fraction still
makes somatic activation likely.

This distinction matters:

- **Structural connections** measure stored topology and current vectorized
  runtime cost.
- **Active connections** measure nonzero dendritic contributions and are a
  useful proxy for conditional inference capacity.
- **Active neurons** are dense in the present architecture and cannot be used
  as a sparsity proxy.

An aggressive clip-sweep experiment collapsed same-sign neurons with identical
binary firing masks. It found 126–246 candidates per clip, but source-clip MSE
increased by 119×–712×. Equal firing masks conceal activation-magnitude and
outgoing-path differences. Co-firing is a Hebbian association signal, not
evidence that ReLU neurons are interchangeable. Detailed negative results are
in [Unsuccessful and inconclusive experiments](UNSUCCESSFUL_EXPERIMENTS.md).

## Calibration and scene-local bootstrap

Before correction, 256 unlabeled frame pairs calibrate connection thresholds
from source-activation quantiles. For target activity $\rho$:

$$
q=1-\rho,
\qquad
b_{ij}=w_{ij}\,\mathrm{quantile}_q(x_i).
$$

This prevents initial gate starvation without changing random weights.

Calibration controls aggregate activity but does not guarantee that every
connection participates. Each clip therefore begins with a 32-observation
homeostatic window. A hidden connection that remains silent and has never
received nonzero local correction gets one 10% threshold reduction. Once it
activates and receives correction, it is permanently exempt.

In a matched 3,000-observation run, this mechanism lowered 5,760 dormant
thresholds. One-step F1 and MSE were unchanged; rollout MSE improved only from
`0.024110` to `0.023578`. On the repeated training clip, control and
homeostatic models both beat persistence by about 43%, with homeostasis
marginally worse. Bootstrap works mechanically but has not yet improved
generalization.

## Scene diversity and predictive depth

The controlled scaling sweep trains on 1/2/4/8/16 `all_bowls` clips and
evaluates both unseen `all_bowls` clips and separately distributed validation
scenarios.

With one hidden layer and a fixed total 10,000-observation budget,
same-scenario holdout gain improves from `-27.9%` at one clip to `+0.7%` at
sixteen clips. Diversity helps even as exposure per clip falls.

With 10,000 observations per clip, the sixteen-clip one-layer model reaches:

- `+42.9%` training MSE gain;
- `+10.8%` same-scenario holdout gain; and
- `+3.4%` cross-scenario validation gain.

This is the first cross-scenario result better than persistence.

Two layers fit one repeated clip better than one layer (`64.4%` versus `49.7%`
training gain), but transfer remains worse. At sixteen clips, two layers reach
`+4.5%` same-scenario holdout and `-37.9%` cross-scenario validation. Their
validation path uses about 23,141 active connections per frame versus 5,161
for one layer, consistent with excess activity or correction crosstalk.

The transfer gap shrinks with data and exposure, but current endpoints do not
distinguish slower convergence from faulty deep credit assignment. Required
diagnostics are per-layer correction RMS, inverse-replay reconstruction error,
active-path coverage, and alignment with a backprop gradient used only as a
reference.

Reproduce with:

```bash
python -m experiments.video.depth_scale_sweep
```

Detailed rows are written to `artifacts/physion_depth_scale_sweep.csv`.

## Width, active parameters, and fan-in scaling

At fixed locality, widening increases structural fan-in and summed activation
magnitude.

Initialization uses representative unlabeled frame pairs to estimate active
fan-in while walking the layers in forward order:

$$
\bar n_j=\mathbb E[\mathrm{active\ incoming\ edges}_j],
\qquad
s_j=\frac{1}{\max(1,\bar n_j)},
\qquad
w_{ij}'=s_jw_{ij},
\qquad
b_{ij}'=s_jb_{ij}.
$$

Scaling both terms preserves each initial gate decision:

$$
\max(0,w_{ij}'x_i-b_{ij}')
=s_j\max(0,w_{ij}x_i-b_{ij}),
$$

while controlling contribution magnitude.

Hidden-to-hidden transitions are normalized. The input and output layers retain
their external coordinate systems. After normalizing a hidden transition, probe
activations are regenerated and the next layer's thresholds are calibrated to
the new source range. Positive/negative pairs, locality, sparse activation, and
inhibition therefore affect the measurement directly. Inverse replay and later
parameter updates retain their original magnitudes.

An active inference scalar is the weight or threshold of an active edge. PI
state is training-only. This is a representational proxy, not a runtime claim:
the current vectorized implementation still evaluates every stored edge.

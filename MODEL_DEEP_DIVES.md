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
correction, active-path plasticity replay, and self-supervised video prediction.

## Calibration and scene-local bootstrap

Before correction, 256 unlabeled frame pairs calibrate connection thresholds
from source-activation quantiles. For target activity $\rho$:

$$
q=1-\rho,
\qquad
b_{ij}=w_{ij}\,\mathrm{quantile}_q(x_i).
$$

This prevents initial gate starvation without changing random weights.

Calibration controls aggregate edge activity but does not guarantee sparse,
stable neuron firing. Hidden neurons track their firing rates over fixed
windows using persistent exponential averages. Each neuron's setpoint is its
healthy firing rate measured during stochastic initialization rather than a
shared population target. Outside a deadband, excitatory thresholds rise and
inhibitory thresholds fall above the setpoint; the directions reverse below
a small recent-frame probe updates this slow controller only at the pruning
cadence; fast plasticity-replay correction remains per observation.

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

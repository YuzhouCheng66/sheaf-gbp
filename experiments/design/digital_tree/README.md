# Quantized messages on a tree

Compare learned low-rank and spectral controls, lookup tables and quantized readouts. A stronger learned comparator changes the ordering in some regimes.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

## Reproduce the extension

Use an allocated CPU node with Python 3.11, NumPy, SciPy and CPU PyTorch. The original PBS jobs loaded PyTorch/2.1.2-foss-2023a with single-threaded BLAS per independent shard. For an entirely new directory outside this release choose one of the following.

    python3 -B replay.py /absolute/new/experiment gaussian
    python3 -B replay.py /absolute/new/experiment all

Use different fresh directories for separate runs. The first command computes all new synthetic comparisons without network access. The second also retrieves the public archives and runs all new real-data tasks. To stage the latter separately, start with the data mode on a fresh directory and follow with wearable mode on that directory on an allocated node. Direct downloads require access to upstream data and compliance with their terms. The raw and prepared hash manifests pin the inputs. The original scheduler files document resource allocation and original output paths. The replay script executes the successful modules sequentially without submitting jobs. Processor, library and downstream data changes can affect timing or numerical results. The offline checks concern the original recorded results. A fresh full retraining from this zip is not part of the offline checks.

## Data dictionary

In results/shift every new filename starts with whisper-. The corresponding protocol notes are in shift/WHISPER*.md. The studies were sequential. The first wearable question was motivated by the Gaussian result. The transfer questions followed REALDISP. The new fixed-code comparisons, pruning, routing and finite-menu pricing are exploratory. See the [linear tree controls](../linear_tree/).

* low contains the restricted vector-code comparisons. In these files gain uses a conditional cross term and ratio divides by the width-specific real optimum.
* pop contains one threshold-selected row for each variance and sensor grouping. The t column here is a threshold and lam is the prior variance. table stores threshold, 16 relay labels, 256 by 4 collector digits and reconstructions in width, input, coordinate order. check contains the independent Monte Carlo checks.
* price is the two-worker matched study. menu and library use the 45 protocols per variance. Here t is the prior variance. The zero row uses noise-only conditional moments. In menu, worst and mix are digital-menu fractions and realratio rescales the real-reference choice by the digital denominators. These are restricted-library comparisons.
* recode and choices give the stronger width-specific redesign and its 720 per-policy records. The raw recode field unrestricted uses the leaf converse alone. The main text and summary.csv field combined use the minimum of the leaf and central converses in d=4, with a quadrature-based numerator. See combined.py for the exact rescore.
* wear and cross contain the first wearable experiments. network and xnet are the neural comparison. aux and xaux track the auxiliary network. rd denotes REALDISP ideal placement, sf self-placement, hg HuGaDB and ds DSADS.
* pair contains the fixed-leaf merging study and improve its training refinements. prune contains subset controls. route uses the matched compiled cost implementation. For quota use at most one sensor per original relay. The free subset variants can require rewiring. Indices in choice are relative to the remaining sensors after removing the target. Inference timings exclude sensor acquisition, communication and serialization. Bits are logical payload. The initial select arm of pair charges every sensor, and the pair arm of route implements the same rule with inactive leaves suppressed.

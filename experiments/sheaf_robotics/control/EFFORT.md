# A fixed-message experiment on control effort

The scalar protocol reduced traffic but raised the integrated squared force in the earlier eight-panel study. This follow-up fixes the original 8-bit feedback and quantization settings. It changes only which neighbor helps and how the source and helpers realize a fixed nominal wrench. Two new streams, 54318347 and 54327227, each supply 128 episodes per panel. All arms are paired within an episode. Panel index i adds 2081 i to each seed.

On a CPU compute node with the files described in README.md, use the following commands.

    . ./local_env.sh
    python3 -u effort.py

The search uses precomputed geometry and covariances and sees no outcome samples. The original allocation goes to the farthest neighbor. The pairwise rule minimizes the expected squared force for each source separately on those same links. The joint rule fits all lifts at once. The selected variant starts from the joint farthest allocation and chooses one helper per source by coordinate descent, with at most three sweeps. The noise variant repeats this procedure using just the sensor covariance in the lifting objective while retaining the original Gaussian posterior map and quantizer. The two-helper variant adds a second distant neighbor to the selected one wherever possible and fits the joint lifts again. It pays for both deliveries. The last control is the ordinary full tree with float32 messages and minimum-norm grasp decoding.

The primary outcome is the sum of applied squared force over time and all handles, multiplied by the simulator time step, on episodes where both the original and candidate succeed. Each contrast uses its own intersection. The all-arm successful intersection is separately tabulated to make the selection effect visible. Mean effort savings equal the original minus candidate on the same draws. Positive values favor the candidate. For interpretation, the nominal theorem concerns a force-allocation surrogate. A reduction in squared force need not imply a reduction in work or a gain in safety.

The output folder contains design.json with support identities and ideal pre-actuation checks, summary.json with the pairwise and common-intersection results, and episodes.npz with raw arrays indexed by panel and policy. The original eight outcome columns are followed by the mean requested force norm per handle and tick, the corresponding post-disturbance magnitude before clipping, the requested and preclip squared-force integrals, and the peak preclip magnitude. The script checks the original farthest and tree implementations against the previous simulator loop on the first batch.

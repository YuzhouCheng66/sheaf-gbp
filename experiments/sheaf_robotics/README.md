# Sheaf GBP in cooperative transport

The useful design choice is **which component one robot should ask its neighbor to supply**. A planar handle can deliver two force components, with an induced moment set by its position. A neighboring handle with a nonzero lever arm can supply the missing moment through an equal and opposite force pair. The sender and helper share the same quantized scalar. This allows a different actuator allocation from a tree that first reconstructs the entire state.

## Verify offline

From this directory, use Python 3.11 or newer with NumPy and assertions enabled.

```sh
python3 -B audit.py
```

The audit checks file hashes, the direct Gaussian comparison, the six-view primary comparisons at widths two and four, and every archived transport policy. It recomputes episode counts, contact and success rates, bits and packet counts, the main compact-tree interval and the selected helper's effort savings. It reads numeric arrays with pickle disabled. No simulator, network or model weights are needed.

## Where the reduction comes from

For handle position $b_j$ and a quarter-turn matrix $J$, write the desired contribution to the planar wrench as $(F_j,\tau_j)$. The force $F_j$ at this handle already produces moment $(Jb_j)^\top F_j$. The only residual is

$$
m_j = \tau_j - (Jb_j)^\top F_j.
$$

Choose a helper at position $b_i$ and write $d=J(b_i-b_j)$. If $d\ne 0$, add $m_j d/\|d\|^2$ at the helper and subtract it at the source. Net force is unchanged and the moment increases by $m_j$. This linear projection is the edge's restriction map. Quantization changes the transferred moment. Short lever arms, saturation and imperfect calibration can affect the outcome. See the [controller](control/control.py), [team estimator](control/team.py) and [design changes after pilot trials](control/DESIGN.md).

An ordinary Gaussian factor implementation can realize this same projection. On the first 4,608 paired episodes, the projected and matched implementations both succeeded 3,482 times. Their active ticks, contacts and success flags agree row by row. A [separate 1,248-instance test](results/compare_plain_gbp.json) compares a shared three-coordinate projection of a 16-dimensional state with [independent three-dimensional GBP](core/compare_plain_gbp.py). The maximum recorded discrepancy is below 2.4e-13. That equivalence check concerns those factors and projections.

## Quality, coordination rounds and payload

The compressed-tree study uses eight simulation panels and 256 episodes per panel. Success counts pool all 2,048 episodes for each policy. **Rounds and bits refer to the base 12-handle graph per active control tick**. A different handle count or graph changes those costs.

| Controller | Successes | Success rate | Rounds | Payload in bits |
|---|---:|---:|---:|---:|
| Residual moment, 8 bits | 1,545 | 75.44% | 1 | 96 |
| Reduced tree, 4 bits per coordinate | 1,440 | 70.31% | 8 | 240 |
| Reduced tree, 8 bits per coordinate | 1,539 | 75.15% | 8 | 480 |
| Full tree, 32 bits per coordinate | 1,554 | 75.88% | 8 | 2,112 |

The 8-bit scalar design saves 80% of numeric payload against the 8-bit reduced tree. Its paired success difference is +0.29 percentage points with a 95% interval of −0.64 to +1.22. These data support a communication saving. The success difference remains uncertain. The full tree has more successes, and a separately tuned 4-bit scalar policy also has 1,554. The [complete comparison](control/compact/summary.json) includes every width and gain control.

The trials track an archived 107-step reference under noisy sensing and actuation. Numeric delivery costs exclude headers, packet coding, reference distribution and offline calibration. Rounds measure synchronization, not CPU latency. Reported seconds describe simulated motion. These results do not establish physical robot safety, route planning performance or radio savings.

### Designs, controls and limits

| Evidence | Episodes per policy | What changes |
|---|---:|---|
| [Initial validation](control/summary.json) | 4,608 | 23 policies with [frozen settings](control/frozen.json), including matched Gaussian, raw and diagonal identity, local-only, tree, missing-message and direction controls |
| [Second holdout](control/follow/summary.json) | 3,072 | 17 controls for matched gains, calibration, quantization, shared directions and collision interpolation |
| [Compressed tree](control/compact/summary.json) | 2,048 | 8 policies with [fixed gains and separate quantizer calibration](control/compact/plan.json) |
| [Force allocation](control/effort/summary.json) | 2,048 | 7 policies for helper choice, force sharing, noise weighting and additional deliveries |

Each stage uses fresh draws. Pair rows **within** a stage only. In the [effort experiment](control/EFFORT.md), selecting helpers and optimizing the force allocation reduced cumulative squared applied force by 2.74% relative to the original allocation on 1,523 jointly successful episodes. Conditioning on joint success changes the population. This statistic cannot be interpreted as mechanical work or as an unconditional safety benefit.

### A related test outside robotics

On the [UCI six-view experiment](previous/mfeat/README.md), a source view predicts the other five views of a digit. With two scalar slots per destination, the directed linear encoder has MSE 0.74304 against 0.80494 for a shared two-dimensional encoder. It improves 29 of 30 ordered pairs. The pairs reuse images. If a shared ten-dimensional vector can be broadcast once for the same nominal budget, its MSE is 0.62130. The advantage depends on how deliveries are charged. These are tests of linear encoding. See the [primary scores](previous/mfeat/scores.json), [paired split diagnostics](previous/mfeat/EXTRA.md) and [source attribution](previous/mfeat/README.md#attribution-and-data).

## Fresh computation

Use a Linux compute node for the simulation. The [technical guide](control/README.md) gives the CPU environments, commands for all shards, outcome columns and the PyTorch 2.1 compatibility wrapper. The following commands start in this directory. They copy the required implementation into fresh storage and fetch the simulator and reference trajectory separately. Use upstream files in accordance with their terms.

```sh
set -eu
work=$(mktemp -d)
rev=4a45c66f271cd759d0b825aeacc019c96ee1c520
git clone --no-checkout https://github.com/YuzhouCheng66/sheaf-gbp-control.git "$work/upstream"
git -C "$work/upstream" checkout --detach "$rev"
cp -R core "$work/"
mkdir "$work/control"
cp control/*.py control/*.sh control/simulator_manifest.json control/frozen.json "$work/control/"
python3 -B "$work/core/compare_plain_gbp.py" "$work/upstream" > "$work/plain.json"
cd "$work/control"
python3 -B prepare_vendor.py "$work/upstream"
. ./local_env.sh
python3 pytorch21.py compact_tree.py
python3 pytorch21.py effort.py
```

These commands reuse the frozen feedback settings. The original and second holdouts start with pilot tuning. Follow [the full stage sequence](control/README.md#reproduction-on-a-compute-node) in a fresh copy for those. To replay seven batches against deposited results, stage the [seven pinned simulator files](control/simulator_manifest.json) in a disposable copy of the complete package and run `check_control.py` from its `control/` directory with `local_env.sh` sourced. The ordinary GBP equivalence test uses the full upstream checkout. The supplied archive contains derived results only.

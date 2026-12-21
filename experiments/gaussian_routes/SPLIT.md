# Dividing the posterior calculation after the initial MPI replay

In the first replay native Allreduce won the communication stage in all 18 configurations after taking the median of the three job medians. Matrix inversion was then repeated on every worker. Test whether distributing the calculation changes this conclusion. Use the identical two hosts, eight ranks, synthetic inputs, update patterns and randomised paired trial design. Batch sizes 32 and 512 permit equal partition over all ranks. Add 2048 as a bandwidth stress case. The one-observation case has no parallelism along the batch dimension.

1. Native packed Allreduce with redundant posterior evaluation at every worker.
2. Native packed Reduce_scatter_block, posterior on one eighth of the batch, native Allgather of the packed solved posterior. This strong comparator has no knowledge of the update pattern.
3. Same balanced readout with separate dense information-vector reduction and a precision Reduce_scatter_block. Keep both dense as a packing control.
4. Exploit one active site per host. Replace dense precision reduction by a host-local Scatter of its update and pairwise summation across hosts. Use a single owner for each partition. Fall back to dense if all active.
5. Use a local reduction of all vectors to the active leader, then a packed Reduce_scatter_block between leaders and leader-only posterior solves. Gather and broadcast solutions. Compare the identical hierarchy with a dense local reduction. Both assign each independent frame to a root in the active set.

Inputs are local likelihoods. Require every worker to reconstruct every latent posterior mean and full covariance. Include packing of partial results, collective operations and unpacking in the timed path. Match precision, CPU threads and input data. Packet lengths for vendor collectives are outside this benchmark. Test three independent allocations with 31 repeated measurements per setting. Summarize the median of per-allocation medians and separately record the 95th percentiles. Comparisons with methods 2 and 3 must identify any benefit of using knowledge of active sites.

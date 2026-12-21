# A prospective test of routing for Gaussian inference

This plan precedes the new compute runs. It separates matched inference from model fit. The base studies on binary trees, Sheaf interfaces, graph bottlenecks and uncertain bandwidth remain under [papers](../../papers/README.md). Paper 1 stays frozen. No model-pairing metric contributes to this study.

## Hypothesis and observable failure

Hold the statistical precision, realized evidence and node partition fixed. Rewire the **communication tree** among existing sites, retaining all Gaussian factors. Endpoints can be clusters. For each subtree away from a site with a varying local precision, predict the number of real scalars per inference from three quantities.

* The rank r of the precision across the cut controls posterior means with feedback. Both directions together cost 2r.
* For each requested linear functional of a local covariance, pull its matrix back to the varying site via the prior covariance. Their span inside the receiving subtree has dimension q. Predict a total of 2r + q with feedback.
* A reusable Gaussian cavity must support any future outside evidence. A precision change visible in t directions predicts 2r + t(t+1)/2. Static precision gives t = 0. Test an unrestricted positive definite block change, not just a rescaled identity.

These are dimension claims under continuous fixed schedules, public setup and noiseless real coordinates. We will count actual arrays sent, verify outputs against a dense solve and distinguish floating-point bytes from a bound on bits. A payload mismatch or a posterior disagreement above 1e-8 on the controlled, well-conditioned cases calls the implementation into question. Report setup and execution costs independently. Do not attribute a benefit to changing the name of a matched factor solver.

## Locked controls

1. A three-site sheaf has separate coordinates for each incident edge. Channel counts on sc, sl, cl are k+1, k, k+1, coupling 1/2 and unit diagonal. For k = 3 and tree centers c, s, l, predict traffic 28/30/30 for means, 38/37/41 for means with coordinate variances, 50/46/56 for means with local covariance blocks and 62/46/68 for reusable cavity messages. Check all centers, including the losing ones. These are constructed mechanism tests.
2. Compare full ordinary block GBP, exact restricted messages, feedback, a stale precision approximation and centralized direct inference. Include the cost of simply shipping the local precision update. Vary the degree limit or allowed edges. Verify small optima against all labeled trees. An unchanged optimum is a valid negative result.
3. Use Multiple Features and SARCOS as measured signals in simulated Gaussian observation channels. Use training-only covariance with fixed shrinkage. Hold out test rows, use all sites as possible update locations, and report clean-signal reconstruction separately from error relative to the matched posterior. Estimate both inference and communication costs. These are replay tasks, with no claim about a wireless deployment or classification accuracy. Keep the official split separate from stress splits.
4. Return to the binary tree problem. Compare the exact discrete posterior with the moment-matched Gaussian mean and compare the latter with routed implementations. The gap to the discrete posterior should survive exact rewiring. MPNNs and existing graph heuristics remain historical comparisons on their original tasks.

## Decision rules

The primary engineering endpoint is communication at matched posterior accuracy. Report solver times even if direct inference is faster. Real examples need not exhibit the topology reversal in item 1. Report ties and the cost of degree or routing constraints. A uniform reduction in model error, runtime and traffic is not predicted. Revisions after seeing outputs must be labeled exploratory. Keep raw inputs outside version control.

# Range sensitivity for the continuous instrument replay

In the first replay the official rank-two rotating restriction gave a high-rate slope near zero. Some of its messages clipped. Test clipping causally with exactly the same observations and fitted model. Retain the original rates and every original result. This follow-up is exploratory.

1. Use an unbounded uniform grid at the original resolution to isolate clipping. This diagnostic can exceed the nominal codebook and is infeasible under the rate cap. Report no engineering gain for it.
2. Use finite ranges eight times the validation maximum instead of twice, at the same prices and bit depths. This is a common factor for all fields, fixed after seeing the failure. Larger ranges can hurt at moderate rates. Separately count source, bridge and return saturations. No other parameters change.
3. Evaluate the high-rate KL slope on the original last six points and the operating point at 90. Compute all sites' error and KL. Retain both splits and all three ranks. Recheck separate precision and information contributions. If a finite code still saturates, keep the result. The diagnostic is an explanation only.

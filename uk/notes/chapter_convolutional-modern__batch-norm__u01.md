# Notes on chapter_convolutional-modern/batch-norm.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 05:23 UTC)

- e56249eb: The dry-run number warning for 2.0 is a false positive. Ukrainian prose uses the decimal comma, so the translation has 2,0.
- e8b34625: One quarter bounds the sigmoid derivative. The translation attributes the factor to the sigmoid, since the affine part of each layer can also change the gradient magnitude.
- 14583b99: The displayed variance is just below 1 only when epsilon is negligible relative to the sample variance. The translation makes that condition explicit.
- 8a3b4680: The exact scale invariance in the worked example assumes epsilon can be neglected, as in the preceding calculation. The additive shift cancels exactly.
- 9120362f: Recovering the original feature with the stated scale also assumes the small denominator correction can be neglected.
- cf7aaf74: Sigmoid outputs near 1/2 are in the near-linear region, away from saturation. The translation retains the clustered outputs and the small-denominator approximation. The inverse standard deviation is a factor in the backward pass, whose full derivative also accounts for the dependence of the minibatch mean and variance on the inputs.
- e2a9f2c0: A strict increase in the weight norm requires a nonzero update. The translation states the nonzero-gradient condition for the positive learning rate under discussion.
- 1fb35e28: The approximately 60% result is for the 10-epoch comparison with a cosine schedule in u02. The approximately 73% result in e56249eb is from the earlier LeNet run.
- c8cc1b00: “One statistic per channel” means one value of each statistic per channel, as the prose specifies both a mean and a variance.

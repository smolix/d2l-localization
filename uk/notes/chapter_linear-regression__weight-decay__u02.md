# Notes on chapter_linear-regression/weight-decay.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- a04b02fa: Rank is at most 20 in the 20-example exercise, so the matrix has at least 180 zero eigenvalues.
- 34461345: the second-moment matrix is a covariance matrix under the centering assumption from b2d9375f. The translation makes that condition explicit.
- 1d54113c: the shrinkage factor multiplies the fitted coordinate along the eigenvector.
- ab762a42: the displayed ratio is the root-mean-square scale of the true coordinates in the eigenbasis. Individual magnitudes may vary.
- b41b9fdf, 726e8dea: the per-step contraction is exact for full-batch gradient descent. The translation presents the 15-step calculation as an approximation for the minibatch SGD experiment.
- 75036030: the interval includes losses below the constant-model benchmark. The translation uses «часто», consistent with 15941bf7.
- 3c7644a3: the formula halves the coefficient itself. The translation describes the coefficient threshold.
- 4ac8d736: the positive eigenvalue in the difference direction gives a small nonzero factor. The translation describes near-zero shrinkage.

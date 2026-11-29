# Notes on chapter_linear-regression/linear-regression-scratch.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- 0c91ca15, ac1c3252, 6ec9bfe6: False glossary matches for bias. The Ukrainian style guide specifies «вільний член» for the regression intercept in these blocks.
- 348530b5: The displayed loss is half the mean squared error. The translation follows the formula and the code.
- 99101c97: The stated shapes apply to full minibatches. The last minibatch has 8 examples, as specified in d3378927 and shown by the code.
- bac96f95: The expression for the initial residual uses the zero-weight approximation. The actual initialized weights are small random draws.
- 079d514b: The source calls the displayed matrix a sample covariance matrix. It includes the intercept column, so the translation names the displayed expression as the sample uncentered second-moment matrix.
- 35b439d3: Uniform sampling gives an unbiased gradient estimate, but individual updates need not move the intercept monotonically. The translation describes the upward movement as typical near initialization.
- 84b2d4bf: The prose says “weights” while the displayed pair also contains the intercept. The translation names both.
- 0e672b88, 0154e750: The factor of 100 is approximate for this finite dataset. Scaling one feature does not in general multiply the largest eigenvalue by exactly 100.

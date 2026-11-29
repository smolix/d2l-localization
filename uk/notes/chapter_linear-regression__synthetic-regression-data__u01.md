# Notes on chapter_linear-regression/synthetic-regression-data.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- 007751a8, 4dc08b7b: False-positive glossary warnings for “bias”. The verified regression term is «вільний член».
- 956882f2: “Closed-form” describes the solution derived from the normal equations.
- fd42669e: The Cramér–Rao comparison is with the least-squares estimator conditional on the fixed design.
- 26bd0fb8: The covariance formula is conditional on the design matrix. Its conditioning is stated in prose to preserve the source formula.
- 7fb8973a, 4d99c362, a571df4e: The thresholds are diagnostic criteria. A correct implementation can fail by chance because parameter errors and empirical losses fluctuate.
- 0e314633: Reusing the same JAX key can produce dependent draws. The two calls shown request different shapes, so identical outputs are not guaranteed. [JAX documentation](https://docs.jax.dev/en/latest/101/random.html)
- 149b790b: The band is measured along the vertical axis, as the additive label-noise model implies.
- 2eff2f8a: The true-parameter terms cancel when forming the estimation error from the least-squares solution.
- 3168b44a, 9d5dac77: The displayed second moments estimate the variances because the feature means are zero. The off-diagonal decoupling is approximate.
- ba157fba: The covariance formula assumes full column rank. The variances grow as the features approach exact collinearity.
- 628ea3a3: The factor of about seven applies to the typical scale of weight errors.
- b068f1be: Orthogonality to the second feature uses the independence specified by the data generator.
- b38b5dce: The variance stated is for the normalized difference direction. The predictions depend mainly on the well-estimated sum.

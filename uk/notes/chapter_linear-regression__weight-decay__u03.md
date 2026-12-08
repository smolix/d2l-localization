# Notes on chapter_linear-regression/weight-decay.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- e2aa15a0: The optimizer adds the decay term separately, so doubling the gradient of the data loss does not double the decay term. The source’s wording about multiplying by the loss gradient is misleading.
- 142c3a5e: The sharp corners belong to the constraint region of the equivalent constrained problem.
- 3fb0d4b3: The per-step formula in part (a) is exact for full-batch gradient descent. The translation specifies this to distinguish the formula from the minibatch experiment, as in u02.
- 0f14076e: In part (a), gradient descent refers to the data loss. With a penalty, the optimizer can still shrink components in the null space.
- 00b36fae: The inequality includes the interior, so the translation uses «куля» for “sphere”, consistent with u01.
- 6849d372: The eigenvalues are those of the feature second-moment matrix formed from the design matrix, as in u02.
- 9a18c861: “Lipschitz slope” denotes the Lipschitz constant for the linear predictor under the Euclidean norm.
- 68a148ea: The ratio in the formula compares the noise variance with the prior variance of the weights.
- 46a15796, 90d19965, 2d516e0f, 024a5fac, 142c3a5e, 790c804a, 0f14076e, 2b37fcbb, 9a18c861: False-positive glossary warnings for “bias”. These anchors refer to the linear regression intercept, so the style guide’s «вільний член» applies.
- `f004ea9f`: Removed forbidden English gloss in exercise (§6)
- `357f75db`: Unified bullet lead-in period inside bold and concise telegraphic slide register (§7)
- `cc7c8950`: Unified bullet lead-in period placement inside bold
- `d05c6f63`: Removed conversational pronoun 'нашому' on slide (§7) and unified bold lead-in period
- `545920f3`: Unified bullet lead-in period placement inside bold

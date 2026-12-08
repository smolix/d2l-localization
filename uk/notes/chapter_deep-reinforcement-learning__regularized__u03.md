# Notes on chapter_deep-reinforcement-learning/regularized.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- a8b4f3bf: The source omits discounting in the informal description of the earlier step. The translation mentions it, as in the general Bellman equation, and states when the soft value is strictly below the largest reward.
- 3a317166, b89dce5e: The reported optima are computed numerically by finite iteration. The monotonicity guarantee is for exact optima, and the reported Bellman residual bounds the numerical discrepancy in the equation.
- 14f63fd9: The value 3.7 nats is the divergence at the peak, which corresponds to a moderate penalty weight, rather than a value of the weight itself.
- 90573b49: The source title mentions best-of-N, but the three questions on the slide cover baseline invariance, the loophole threshold, and selection of the penalty weight. The title follows the source.
- `79cc524d`: Added closing comma of participial phrase and streamlined :numref: reference.
- `3436b4dd`: Harmonized soft actor-critic and actor-critic terminology.
- `6a85c1aa`: Refined glosses, cross-references, and Ukrainian grammar per style.md §§1–10.

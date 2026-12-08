# Notes on chapter_generative-adversarial-networks/objectives.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- f7a226f3: The logistic minimax value is an affine function of JS, as shown at 3f48aaea. The translation says JS determines the value.
- eced794a, 7fd92f85: Convexity in the measure does not guarantee convexity in generator parameters. Nonconvexity of a particular parameterization is possible rather than necessary.
- 55a85e78: False-positive number warning. «Трикомпонентну» preserves the 3-component count.
- c21b2e3b: False-positive number warning. «Першого порядку» preserves the 1 in Wasserstein-1.
- 2367903b: False-positive number warning. «Трьома» and «трьох» preserve the layer and mixture component counts.
- c3cf71c3, 2ac2aa22: The result concerns the Bayes-risk gap for symmetric margin losses with an unconstrained critic under the stated finiteness assumption. The lead-in and slide title use the symmetric setting of the proof.
- d1b97b41: Zero is an optimal constant score for the losses discussed here. For arbitrary symmetric nonconvex losses, the best constant score can be nonzero.
- 6fef01ab, c8ed785d, 4a6bb0e7: The ratio-based derivation as written assumes p is absolutely continuous with respect to q. An f-divergence for general measures uses the usual extension on the singular part.
- e84895f9, 0989a0db: The upper bound by the constant-score Bayes risk uses nonnegative losses, as specified later in the self-check.
- 6023ceba: The two Gaussians have the same full support. The slide refers to increasing separation between the distributions, as in the numerical experiment.
- 74aa0cea: The experiment shows close tracking of the theoretical links, as stated at 3b107ff7. The translation reflects that empirical result.
- 891a5aec, 5c767302: The monotone link is shown for the listed losses. Symmetry of the Bayes risk by itself does not ensure a monotone score for an arbitrary margin payoff.
- 78b24c83: The later training loop evaluates JS every 200 steps.
- 28a91d63: The equality pairs the raw critic score with its negative at a common input. The preceding sentence uses the same letter for the signed score passed to the payoff.
- `e56c1697`: Remove forbidden English gloss in table_row while keeping acronym RKHS (style.md §6)
- `6b488470`: 3rd-person slide register matching EN 'Every classification loss scores ...' (style.md §7); Complete grammar with 'оцінює ... порівняно з ...'
- `f0b922d8`: Concise telegraphic slide style without 'маємо' (style.md §7)

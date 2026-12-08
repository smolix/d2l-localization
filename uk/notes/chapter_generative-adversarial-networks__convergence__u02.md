# Notes on chapter_generative-adversarial-networks/convergence.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- ca520296: The factor reduces the excess payoff over equilibrium in the Gaussian-shift example. The prescribed shift of the mean stays fixed.
- 704835f9: The grid comparison checks the listed values of gamma, so the 1% statement is limited to those values.
- 5490029c: The identity is for the integral in the penalty, before the multiplier gamma. Integration by parts assumes the boundary term vanishes.
- ae769464, 97b8be21: The JS approximation is local and applies to the logistic loss. The Sobolev expression is the leading asymptotic term and includes a coefficient that tends to zero.
- 43a22a09, 882511bf, ca520296: The filter suppresses short spatial scales, corresponding to large wavenumbers. The cutoff in the slide and table is for the logistic loss.
- afaabf95, 589072f4, 192f1bc6, d5b411bc: In the implementation the penalty arrays and reported means are unscaled. Earlier mathematical definitions of R₁ and R₂ already include gamma/2. The table formula is preserved as a protected token and uses the implementation convention.
- a4879047: The table reports the norm-squared statistic averaged over the final interval between checkpoints, as shown in the implementation.
- d6fa9238, e67e6383: The printed losses are interval averages rounded to two decimals, so the slide’s exact-equality claim would overstate the result. The penalty constrains gradients where it is evaluated.
- 1293cab6: Continuity guarantees a connected image. It does not in general guarantee a surface.
- c1fb0c56, dc114740, 3a4d613b: The displayed eigenvalues use the damping coefficient for one penalty in the earlier Dirac-GAN derivation. The positive step-size bound is strict, so it is an upper bound rather than an attained maximum. The exponential-convergence claim for all positive weights concerns continuous time.
- 96136fd7: The unit-circle condition includes equality, but at equality the linearized update has a nontrivial Jordan block. The bounded-band claim uses the strict inequality.
- `e66879ba`: Write 4-digit integers without thousands space (style.md §5)
- `0056605a`: Write 4-digit integers without thousands space (style.md §5)
- `725e9360`: Use canonical 'граф обчислень' (style.md §9) and noun-phrase slide style (style.md §7)
- `72c9740d`: Telegraphic noun-phrase slide style (style.md §7)
- `e5d93ca4`: 3rd-person slide verb matching EN 'Crosses ... plus ...' (style.md §7)
- `b3c4d662`: Noun-phrase slide style matching EN 'Evaluating ... isolates ...:' (style.md §7)
- `5cfed2a1`: Remove conversational 'ви' on slide_text (style.md §7)

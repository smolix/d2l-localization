# Notes on chapter_optimization/momentum.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- 756f357f: The displacement expression lacks the minus sign from the position update. The translation keeps the protected formula and describes the displacement as its negative, consistent with 600f704d.
- fa1b1dbe: “Relative accuracy” denotes a target relative error tolerance here, and the step counts are asymptotic. The measured counts in 204174d9 include the transient.
- f8aa5735, c4df96af: The percentage uses each coordinate’s starting magnitude, as in the page’s `steps_to` convention. The stable run meets that threshold for both coordinates by step 20.
- a0ba2b60: The weight fraction is in the stated range for the illustrated coefficients. The half-life estimate is asymptotic as the coefficient tends to one. The translation preserves both protected formulas.
- 02b8cece, bd79a7bc: The slide says “same” variance. The translation follows the “nearly identical” qualification at 756f357f. The variances generally differ at matched effective step size in the one-dimensional quadratic exercise.
- c97db829, 6a7365e2, 28a82da9, 17ef1ef4: At the critical threshold the roots coincide in a real root. Its sign can be negative, as in the steep direction under optimal tuning. The slide’s positive-root formula and decay without sign oscillation apply to the nonnegative-root branch. The roots are fixed by the parameters and their contributions decay.
- `64d83061`: §7 remove pronoun "нашої" in slide_text

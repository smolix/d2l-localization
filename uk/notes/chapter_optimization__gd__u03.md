# Notes on chapter_optimization/gd.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- cd95b0ad: The doubling of accurate digits is an asymptotic rule of thumb for quadratic convergence. The translation says approximately.
- cde0ae3e: The sign reversal applies to components in directions of negative curvature. The translation specifies those directions.
- 7ade00dd, bf70c3dc: The displayed matrix defines the effective condition number. Compare its condition number with that of the original Hessian.
- ec32a070: Stability presupposes a positive learning rate. The step-count formula is the large-condition-number estimate derived earlier.
- c83dc797: Counting distinct minima from both symmetries requires excluding parameter configurations fixed by a combination of sign flips and permutations. Distinct incoming weights alone do not exclude every such configuration.
- 6a1d80b4: Applying the semicircle law requires the usual Wigner assumptions, including the variance normalization associated with its stated support. Entrywise distributional symmetry alone establishes the first claim.
- aa3677ed: The proven bound controls the smallest squared gradient norm over the first T iterates. The final squared norm is a separate empirical comparison.
- bf70c3dc: The slide gives an O(d) cost without a unit. The translation follows the summary and counts storage.
- 14696181, e48c33c7, babefb6b: The step count is approximate. The stated maximum stable rate is a strict upper bound.
- f64231bc, 03562ec1: The prediction assumes a run that reaches the edge of stability, as described in the preceding unit.
- ace98ed6: At equality the steepest gradient-descent multiplier is −1. The corresponding component oscillates at constant magnitude and diverges only above the threshold.
- 7fa69be4: The decrease is strict away from critical points, as specified in the preceding unit.
- `66808e51`: §6 no added English gloss in exercise
- `8248b32e`: §7 remove pronoun "нашій", 1st-person verbs, and stray comma in slide_text
- `4e0e3516`: Remove stray comma between homogeneous predicates

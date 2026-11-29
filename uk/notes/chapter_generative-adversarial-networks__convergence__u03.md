# Notes on chapter_generative-adversarial-networks/convergence.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- f3db6f33: The alternating-step bounded-band result concerns the stable step-size regime of the linearization. The fine-scale expression includes the prefactor in eq_gan_sobolev.
- 6e8d31fd: The threshold assumes a positive step size and uses the single-penalty damping convention of eq_gan_dirac_pen.
- 1e4201a7: The dual norm in eq_gan_sobolev equals the stated Wasserstein distance after restricting the supremum to linear critics. For disjoint point masses the unrestricted supremum is infinite, since the penalty constrains derivatives only at the two support points. A finite neural network can provide a nonzero gradient across the gap.
- 92f68bc6: The supplied dirac_field implements the logistic payoff as well as the zero-centered penalty, so the exercise asks the reader to replace both. The generator approaches the stated position numerically.

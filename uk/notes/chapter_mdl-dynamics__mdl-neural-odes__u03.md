# Notes on chapter_mdl-dynamics/mdl-neural-odes.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 09:52 UTC)

- baad29a4: “One-layer field” refers to one hidden layer, as in the preceding example.
- c4fc66f0: The ten-percent figure is a relative standard deviation for this field.
- 913446d5: The exact reference computed by the cell is the discrete Euler quadrature sum. Unbiasedness here is with respect to that sum.
- 9e9bfc2e: The unbiasedness claim concerns log-likelihood and its gradient.
- b3110c1f: A single VJP estimates the trace.
- 8a783be6: The Jacobian norm in the Lipschitz condition must be bounded uniformly in the state. The protected expression omits the supremum.
- 87249839: The comparison concerns the i-ResNet contraction bound, which requires a Lipschitz constant below one.
- c16d833e: The penalty encourages straighter, less stiff trajectories. The reduction in solver evaluations depends on the field.
- acdd2a93: The number warning is a false positive. «Одновимірного» and «одношаровий» preserve 1D and 1-layer.
- d446f1bf, f671b1a5: The VJP count is per evaluation of the adjoint right-hand side or of the vector field, respectively. A multistage solver can perform several evaluations per step.

# Notes on chapter_optimization/gd.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- 15c7183b: The English says progress depends only on the condition number under the stability ceiling. Distinguished the best achievable rate from the rate at an arbitrary stable learning rate, which also depends on the chosen step size.
- 4f246c5d: A semidefinite Hessian can also occur at a saddle, and higher derivatives need not always decide the classification. Preserved the examples and clarified the possible outcomes.
- a7df9d17: Positive definiteness is required for a nondegenerate minimum. Separated the random-matrix statement about spectral symmetry from the empirical statement about how eigenvalue signs vary with network loss. Spectral symmetry alone does not establish independence.
- 7a9b13c5, f614500b, 70cc3e66: The cited strict-saddle result assumes smoothness, a suitable step size, and an absolutely continuous initialization. The local escape estimate uses the inverse initial distance and the magnitude of the negative curvature.
- ee1ae004: The linear dependence on the condition number is for the optimal constant scalar learning rate. The translation keeps that scope explicit.
- 88102d7b, 53449900: The recurrence first reaches or crosses the endpoint on step 369. Retained the displayed `$370$` as a rounded count.
- b528e02e: The prose lists two bullets for three properties. The accompanying diagram presents progressive sharpening separately as the third property.
- e9e5fc20: The target accuracy does not imply the displayed equality by itself. The equality balances the two multipliers to reach the target as quickly as possible.
- 018a23dd: The scaled quantity is the component along each eigenvector. The basis vector itself is fixed.
- 694c6396: Made explicit the independent-sign heuristic required for the stated probability.
- f6b484df: Strict decrease requires a nonzero gradient, as in the full derivation in the packet context.
- 7cc06f81: The multiplier describes the linearized step near the minimum. Local repulsion implies leaving a sufficiently small neighborhood, without deciding what happens farther away.
- b20f8be8: Scoped convergence to the example trajectory. Destabilizing one minimum does not imply convergence to another from every start.
- `756fffb4`: §6 remove duplicate intra-file English gloss

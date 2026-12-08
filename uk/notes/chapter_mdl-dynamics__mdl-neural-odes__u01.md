# Notes on chapter_mdl-dynamics/mdl-neural-odes.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 09:52 UTC)

- 110c1108: The negative trace integral gives the change in log density. A single VJP estimates the trace at each field evaluation, which may occur several times per solver step.
- 795a5d87: The number warning is a false positive. «Одновимірне» and «один крок» preserve 1D and 1-step.
- 6069aa9b: The number warning is a false positive. «За одиницю часу» preserves time-1.
- fbecd518: The experiment tests each trained field with its own solver. Fourth-order accuracy belongs to RK4, and the accuracy at test time depends on the solver used there.
- 9ae4bb02: The English heading says “Backward Adjoint Decay,” but the formula and description show growth from the final time toward the initial time in this example.
- 64fb8d88: The stated VJP cost is per evaluation of the adjoint right-hand side. A multistage solver can perform several evaluations per step.
- 3ab86c91: The numerical approximation assumes a unit integration horizon, as in the memory and drift subsection.
- `280e6a9e`: Fix Ukrainian numeral–noun agreement after 3072 and 32×32 (§5).

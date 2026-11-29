# Notes on chapter_reinforcement-learning/optimal-control.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 07:01 UTC)

- 984fbcb8: The source omits the terminal cost matrix from the gain dependencies. The translation includes it because the backward recursion starts from that matrix.
- deb10f65: The source describes the spectral radius as a factor for each step of the state norm. The translation specifies an asymptotic factor because the spectral radius alone does not bound each step in an arbitrary norm.
- f5827be8: The trace term is the increment from this Bellman step. The exercise gives the accumulated offset over the remaining horizon.
- 20e15f8f: The slide’s parenthetical refers to the stationary solution of the discrete algebraic Riccati equation. The translation makes that relationship explicit.
- 5981ea43: “Peak gravity” refers to peak gravitational torque, as indicated by the formula and the motor torque comparison.
- 550f9f3d: “Exact local linear model” means the exact linearization at the equilibrium. The nonlinear dynamics are approximated to first order nearby.

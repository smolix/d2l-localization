# Notes on chapter_reinforcement-learning/optimal-control.md#u04 (codex gpt-6.2-sol (medium), 2026-11-29 07:01 UTC)

- feed7733: The title says “Gaussian”, but the exercise uses only independence, zero mean and the stated covariance. The translation preserves the broader assumptions in the exercise statement.
- 36b5f72e: The notation for the uncontrollable coordinate is underspecified. The translation preserves both input vectors and makes explicit that the input has zero effect on the first coordinate of the stated system. Divergence also assumes a positive state penalty in that coordinate.
- 62e380fc: At the target energy the squared error stays at zero even with nonzero angular velocity. The translation distinguishes nonincrease from strict decrease away from the target. The initial kick uses the maximum allowed torque for one step, so the translation describes it as brief.
- 3ae20b74: The exact one-step equivalence uses the unconstrained linear LQR model with the DARE terminal matrix. The angle bound alone does not ensure that the feedback torque stays within the pendulum’s limits. A finite-horizon call to riccati_lqr approximates the DARE solution.
- b2493278: The source calls both first-order derivatives vectors. For the pendulum, the derivative with respect to the control is scalar. The translation uses “first-order derivatives”.

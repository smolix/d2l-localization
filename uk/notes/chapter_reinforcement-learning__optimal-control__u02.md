# Notes on chapter_reinforcement-learning/optimal-control.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:01 UTC)

- 5ba48bcf: “Underactuated” here describes insufficient motor torque to lift the rod directly. The translation gives the physical limitation.
- 6ff9e26c, 8e266f8d: The stated growth rate is for the unstable component of perturbations in the linearized dynamics.
- bf42e44a, 94fe11da: The static torque threshold applies near the upright equilibrium. Gravitational torque falls back to zero at the hanging equilibrium.
- e0b29754, 0c650c16: The static holding limit and the boundary of the dynamical basin of attraction are distinct. The eventual capture after several swings from 0.60 rad illustrates this.
- d6d8b592: The trajectory first swings to an angle below pi, then goes above pi before swinging back toward zero. The translation avoids saying that the excursion above pi is the initial motion.
- 361fe6f1: The exposition shows a halving sequence for the line search. The implementation tries 1, 0.5, 0.25, 0.1 and 0.03.
- ce823331: At 0.50 rad the motor cannot arrest the fall. At pi the motor cannot lift the rod directly to the top, and gravitational torque at the starting angle is zero.
- 90d2aeaa: “Zero online cost” refers to the absence of online reoptimization. Evaluating the feedback correction still involves computation.

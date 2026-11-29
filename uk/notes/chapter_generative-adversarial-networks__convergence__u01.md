# Notes on chapter_generative-adversarial-networks/convergence.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- c1c55a43: The equilibrium itself is a stationary trajectory. Strict increase alone also allows a zero derivative, so the circular-motion claim is stated for positive payoff derivative, as in the logistic example.
- fa5b8075, 943ae092: The equilibrium remains fixed under simultaneous updates. Strict radial increase applies away from it.
- a8f0af25, 8bbb9d5f: At the endpoint of the stated inequality both eigenvalues are still on the unit circle, but the linearized update has a nontrivial Jordan block at −1. The bounded-band conclusion is stated for the linearization and a strict inequality.
- af678754, ed725751, 1d878eae: The translation states the small-step condition for local discrete convergence, including the positive step size implicit in the Euler bound. In ed725751, the concave function is the payoff ℓ. The corresponding loss has the opposite sign.
- 48cc943c, cccd6a7a: WGAN-GP penalizes deviations from unit norm. The stated Dirac-GAN threshold concerns the linear-payoff example and can depend on the initialization and discretization.
- 9ae46741: The reported distances imply an approximate doubling.
- f22b439f: For nonzero generator parameter the supremum is approached in the limit. There is no finite best response.
- 354c6a88: The log-density ratio is defined where the common density is positive. Outside that region it is not defined by the displayed formula.

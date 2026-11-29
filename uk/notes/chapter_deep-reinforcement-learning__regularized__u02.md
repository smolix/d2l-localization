# Notes on chapter_deep-reinforcement-learning/regularized.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 37fb2ef8: The logarithm of the ratio in the proof is defined on the reference support. Policies placing positive mass outside it have infinite divergence, as explained at 3912cca1.
- 505d003f: The optimal value is the temperature times the log-partition function, as stated at 92915056.
- ef367dee, cf62aa33, fa291fc4: The zero-temperature limit is a point mass when the best action on the reference support is unique. With ties, the limit is the reference renormalized over the tied set.
- 413ca2b2: The reference and greedy policy are limits. Finite positive coefficients generally yield approximations to those endpoints.
- 5fd7646b: The exponential factor scales the ratio to the best action in the reference distribution, as follows from the closed form.
- abb9a2c7: The slide’s displayed update omits renormalization. The translation includes renormalization and gives the objective check to six decimal places. The cell reports the objective check only for beta = 2, while it compares the policies at all four temperatures.

# Notes on chapter_generative-adversarial-networks/objectives.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- c3d48236: Convexity in the distribution can coexist with nonconvexity in generator parameters. The unit-slope result is for the shift examples. The trained ReLU critic interpolates continuously and piecewise linearly. A non-saturating generator loss can transmit the resulting gradient.
- c3d48236: False-positive number warning. «Першого порядку» preserves the 1 in Wasserstein-1.
- d0822db7: The supplied `train_toy` records JS every 200 steps and uses one critic update and a common batch size by default. The two controls require adapting the training loop.
- 84b3b57e: Part three uses the two-dimensional mixtures from the critic-link experiment, as indicated by the supplied critic and grid. The first two parts use a different Gaussian setup.
- `f64d284f`: Remove forbidden English gloss in exercise (style.md §6)
- `fe1858c5`: Remove forbidden English gloss in exercise (style.md §6)

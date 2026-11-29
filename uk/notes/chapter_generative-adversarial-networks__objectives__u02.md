# Notes on chapter_generative-adversarial-networks/objectives.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- 0191e76e, 879ac9d3: The hinge payoff equals the bounded IPM minus a constant. Spectral normalization bounds the Lipschitz constant. The stated cap also requires a bound on the critic output. A single sharp cutoff describes idealized cases such as two point masses. The summary table shows the unsquared critic loss formula.
- 26b9c8c2: The derivative contains a factor proportional to the separation as well as the Gaussian factor, as shown at 4ea948b9. The translation calls the exponential a factor.
- edb4e05b, 5dc8586a: The figure treats infinite optimal JS scores as flat on the two supports. An ordinary derivative is undefined at an infinite score.
- 75587f3d: The reported inequality for the maximum excursion establishes that the generator stays in the arrival region. It does not by itself establish that every later distance is at most the distance on the first arrival step. The translation states the arrival-region bound.
- 2ba39704: “2-layer” is rendered as two hidden layers to match 77f76371 and the `[1, 32, 32, 1]` architecture in the source code.
- 2c7d4ef8, 1ac9d9d8, a5830157: The example computes JS by numerical integration on a fixed grid and records it every 200 steps. The threshold steps are the first recorded steps below each threshold.
- 3822fbdf, 02e91377, 79ac491b, a339ef3e: False-positive number warning. «Першого порядку» preserves the 1 in Wasserstein-1.
- 78404f8c: False-positive number warning. Ukrainian groups 1,500 as «1 500».
- 07949ab4, f2c956ec: False-positive number warning. «Трьох» preserves the three-component count.
- 985bbdcf: The scaling argument uses a test function whose expectation under p exceeds its expectation under q.
- a555fb01, c705792e, 0484d819: The positive slope figures describe magnitudes. In the initial configuration, higher critic scores point toward the data at the smaller coordinate. The saturating run ends near 5.76 with little movement during the experiment.

# Notes on chapter_optimization/gd.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 05:46 UTC)

- 70f552e9: The second-derivative characterization presupposes that the second derivative exists. In the following display, the integral estimate for a negative step needs the reversed integration orientation or the substitution s = τε with τ in [0, 1].
- 7e01987e, 1720bba9, c2b5109c: The multiplier is a linearization near the minimum, and the curvature ceiling concerns stable convergence. An iterate that hits an unstable minimum exactly can remain there.
- 0dbea375: The code also prints the initial loss. The translation retains the source’s list.
- 3e5078ba, e5230551: The runs at the lower learning rate include exceptions. The slide now qualifies its plateau claim to match the experiment.
- d08779fa: The minibatch comparison describes an empirical trend. The prose now makes that scope explicit.
- 61634499: The percentage describes the observed near-threshold regime. The translation keeps it separate from the mechanism above the threshold.
- e2201d53: The reversal toward higher loss applies in directions of negative curvature. A Newton step near a saddle can have components in directions of both signs, so its overall change in loss need not be positive.
- `6f3a90a7`: §6 remove duplicate intra-file English gloss

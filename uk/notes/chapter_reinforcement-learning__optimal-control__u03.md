# Notes on chapter_reinforcement-learning/optimal-control.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 07:01 UTC)

- 799e1572: The question counts independent entries of the symmetric matrix, as the answer at be245716 specifies.
- b7118125: The slide gives 0.000 for both controllers, while the prose at bf667b07 gives -0.001 rad for TV-LQR. Both values are preserved at their respective anchors.
- 933f09ed: The displayed sum is cumulative cost, so the translation specifies the sum of stage costs.
- 43d673c8: “Global closed-loop recovery” describes recovery beyond the old trajectory’s local neighborhood in this example. The local iLQR solver provides no global recovery guarantee.

# Notes on chapter_preliminaries/calculus.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 03:39 UTC)

- 825f904e: The $\sqrt{\epsilon}$ estimate is for the forward difference near its optimal step. It comes from balancing truncation and rounding errors.
- 2aa487b4: The quadratic terms in the Taylor expansions contribute at order $O(h)$ after division by the step.
- d457ddb3: Central differences have zero truncation error on quadratic forms in exact arithmetic, so the best tested step and a usable relative-error threshold depend on the draw and floating-point rounding.

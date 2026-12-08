# Notes on chapter_linear-classification/classification.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 03:57 UTC)

- ac2f57c3: The summary qualifies the invariance of recall by holding the class-conditional input distributions fixed, as in u01.
- 54de36c7: The cited binary threshold assumes zero cost for correct predictions. The exercise starts with arbitrary costs, so the binary check states that assumption.
- 172e14ac: Raising the sick-class weight lowers the decision threshold. Recall increases only if additional positive examples cross that threshold.
- c44b4167: Ten positives among 1,010 examples give about 1% prevalence. The theoretical ROC curve is invariant at fixed class-conditional score distributions. Empirical curves can differ after resampling.
- `12f1181f`: §6 remove added lowercase English glosses in exercise and harmonize singular Fashion-MNIST class names

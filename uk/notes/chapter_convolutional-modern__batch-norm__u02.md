# Notes on chapter_convolutional-modern/batch-norm.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 05:23 UTC)

- 41d61185, a9c1549e: The code reports the largest absolute channel mean and the average channel variance. The additive epsilon makes each variance slightly less than 1 before rounding. The generating distribution has mean 2, while the realized minibatch means are only close to 2.
- e97c29d2, 3b88f3fe: The experiment tests a discrete grid, so “every” refers to every tested rate.
- 9dc5b527: “Immediate convergence” describes an early rise in validation accuracy, which continues to improve after epoch 1.
- 94305245: The rates shown are top-1 errors, as specified in the group normalization comparison in u03.
- 74f1f1c6: The missing-number warning for 0.1 is a false positive. The translation uses the Ukrainian prose decimal comma (0,1).

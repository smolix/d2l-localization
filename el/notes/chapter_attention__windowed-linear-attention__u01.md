# Notes on chapter_attention/windowed-linear-attention.md#u01 (gemini gemini-4-neon (high), 2026-11-28 09:10 UTC)

- 535cd64b, 837adff3, e6db1d18, 9d141887, a260c2f9, dacbd070, d80f2efd: "feature map" here is the kernel mapping $\phi: \mathbb{R}^{d_h} \to \mathbb{R}_+^{d_h}$, not a CNN activation array, so it is translated as «απεικόνιση χαρακτηριστικών» rather than the glossary's «χάρτης χαρακτηριστικών» (possible glossary false match).
- d5394fd5, d7ba6423: "runtime" here means execution time («χρόνος εκτέλεσης»), not software runtime environment («περιβάλλον εκτέλεσης»); in d5394fd5 and 37e4d4b6 "gain" means speedup/benefit («κέρδος»), not normalization-layer gain («απολαβή»).

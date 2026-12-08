# Notes on chapter_linear-classification/generalization-classification.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 03:57 UTC)

- 903e50a8, 855e2278, 7c00662d: The English calls the 10,000 Fashion-MNIST images validation images in the introduction and slides, then calls them test images in the worked example. Exercise a64688b0 identifies them as the official test split, which the chapter used for selection. The translation preserves the distinction between the split's role and its source.
- 2a25c91b, b0400748, 18299ba2, fdcdeefb: “Exact” refers to a finite-sample guarantee. The translation avoids implying exact nominal coverage, since the Hoeffding interval can be conservative.
- 67475f41: The reported coverage near 63% is across simulated test sets at a small sample size. Test sets with no errors reduce coverage because their plug-in intervals have radius zero.
- a729746a, 952fbd7f, f5a9eb3d: The source uses ± with nonnegative radii. The protected math is preserved. In f5a9eb3d, the English heading “Quartering the confidence radius” conflicts with the calculation in dedf2694, which halves the radius and quadruples the sample size. The translated heading follows the calculation.
- f6458173: The displayed vectors with appended coordinates are linearly dependent. The Radon partition and the intersecting convex hulls in the exercise refer to the original points.
- dedf2694: “Feature map” denotes the mapping into a feature space. The proposed «карта ознак» denotes an array of activations.
- f1d76ac9: “Post-training” denotes the timing of evaluation here. The technical lexicon entry for «післянавчання» describes a separate training stage.
- `14cadb7c`: §7 remove conversational pronoun 'ми' in slide_text
- `769d64d2`: §6 remove 2 English glosses in slide_text while keeping acronym (VC)
- `b86a3cbe`: §7 remove pronoun 'ви' in slide_text
- `6139ddee`: §6 omit trailing periods in table_row cells without touching pipes inside $...$ math
- `0df281e3`: §6 omit trailing periods in table_row cells without touching pipes inside $...$ math
- `a82b325a`: §6 omit trailing periods in table_row cells without touching pipes inside $...$ math
- `45886bd1`: §6 omit trailing periods in table_row cells without touching pipes inside $...$ math
- `9308bae3`: §6 omit trailing periods in table_row cells without touching pipes inside $...$ math

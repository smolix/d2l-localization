# Notes on chapter_linear-regression/oo-design.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 03:48 UTC)

- 302be3c1: The code plots the training mean in `fit`, not in `fit_epoch()`. Used an impersonal plotting clause.
- 6af99427: The source describes immediate graph release. Detaching removes the logged metrics’ references to the graph, which can still have other references.
- 800146c7: The slide says memorization is impossible, while 577e31cd says the model barely memorizes any label noise. The translation specifies that the model cannot memorize all 1,000 examples.
- e6257a93: The factor relative to the proper per-example weight is approximately four (3.90625). It is exactly four relative to an example in a full batch (fdb261a1).
- f59e697a: The plot at $x = 0.5$ marks the epoch mean, as shown in the code.
- 4b7f4aae: “Subclass `Trainer.fit`” means subclass the class and override the method.
- 40fdfbb0: The English groups both utilities under inheritance. The inheritance statement applies to `HyperParameters`.
- `31b6a56c`: Removed duplicate English gloss in file (§6)
- `05d75079`: Removed duplicate English gloss in file (§6)
- `624bce41`: Removed forbidden English gloss in exercise (§6)
- `2d23c93c`: Fixed semantic mistranslation of 'not only a linear one' -> 'а не лише лінійну'
- `5d2b6e53`: Ungrouped 4-digit integer in prose (§5)
- `33781f8f`: Ungrouped 4-digit integer in prose (§5)
- `cce5d52f`: Ungrouped 4-digit integer in prose (§5)
- `4b4306cb`: Ungrouped 4-digit integer in prose (§5)
- `02706483`: Telegraphic slide register (§7)
- `9e3959c9`: Concise slide register without 1st-person plural (§7)

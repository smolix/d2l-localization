# Notes on chapter_builders-guide/model-construction.md#u01 (claude fable-5.2 (medium), 2026-11-27 20:48 UTC)

- 3e7fa56c, d311ca34: "edge" is the edge of the module tree, translated ضلع (graph sense, style §10.1), not the glossary's image-edge حافة; a glossary warning here is a false match.
- ca0193bc: "intercepts assignment" is the verb (تعترض), not the regression intercept مقطع; false match.
- 66d0b2e9, 0feda807: "an MLP" → شبكة MLP per the decisions log (the page writes the acronym), not the full glossary term.
- 6b853614, 07dcffb0, 1e4fd6f0: "one SGD step" keeps the acronym SGD as the English does; "one", "single", "two", "four" are spelled out as in the English.
- 1edf8555: "the $2 \times 20$ input batch `X`" is written noun, dimensions, then the name (style §3.2).
- 737ab418, 2cc63625: a short Arabic word (أي، فالعدد) replaces the bare bracket between two code spans (style §3.2).
- 58cac2e5: "Dropout/BatchNorm" → طبقات الحذف العشوائي و BatchNorm (glossary term for dropout; BatchNorm stays Latin).
- 57c6bea6: "بالأسماء" added between two code spans so that they do not join into one left-to-right run (style §3.2).
- 7d26260e: "hyperparameters" → المعلَمات الفائقة, the plural of the glossary term معلَمة فائقة; the glossary warning is a false match (style §9.4).
- `7d9b893f`: Move :cite: after Latin model name to clause end (style.md §15.8)
- `71cac550`: Add class noun وحدة before GPU (style.md §3.3)
- `3b4028d2`: Use plural مدخلاتها for block input data (style.md §10.1)

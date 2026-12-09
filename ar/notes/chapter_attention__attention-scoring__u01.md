# Notes on chapter_attention/attention-scoring.md#u01 (claude fable-5.2 (medium), 2026-11-27 22:53 UTC)

- 8f9827da: "the loss is of no practical consequence" is the everyday word, translated النقص; a glossary warning for "loss" is a false match. "MLP" is written شبكة MLP (logged), not the glossary's long form.
- 2d46eee9, 6c88bd63: "prior" is not a prior distribution here; translated ترجيح قبلي, so a glossary warning for توزيع قبلي is a false match.
- 31410242: the English verb "*saturates*" is rendered with the noun *التشبع* (saturation), so that the gloss does not stand directly beside the Latin name softmax.
- 5b1b13f5 and others: "two queries", "the two" are written as Arabic duals; aed405b2: plain-text "3D" → ثلاثي الأبعاد (style §6), so a number warning for 3 is expected.
- 823659a1: "tokens" is رمزًا مميزًا (accusative with tanwin after the number), and 525a8730: "Trace" is a step-by-step trace (تتبع), not the matrix trace; both glossary warnings are false matches.
- "scaled / unscaled" is المقيس / غير المقيس, as the glossary term and the chapter index have it; the same participle is the logged word for "measured" (منحنى مقيس), and 347a7a9e measures (نقيس) scaled and unscaled scores in one paragraph. For the chapter editor: confirm المقيس, or change the participle to المحجَّم across the chapter.
- `360b0c97`: Insert Arabic connective between English gloss and math formula (§15.8).
- `eedb06e3`: Separate :cite: from English gloss parenthesis to avoid touching parentheses (§15.8).

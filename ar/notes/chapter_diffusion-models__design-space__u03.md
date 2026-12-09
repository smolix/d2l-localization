# Notes on chapter_diffusion-models/design-space.md#u03 (claude fable-5.2 (medium), 2026-11-29 02:04 UTC)

- Glossary: log-SNR is written لوغاريتم نسبة SNR, as in units 1 and 2 and the chapter index; reconstruction term is مقدار إعادة البناء (235bd789), as unit 1 decided with the lexicon's "term (of a bound) → المقدار". Glossary warnings for these two terms are deliberate.
- f2a6dd45: "adaptive ODE solver" is حالّ ODE تكيفي in the table cell, the short form the chapter uses after the acronym is introduced, not the glossary's long حالّ معادلات تفاضلية عادية.
- fae3b5a9, 94398cef, f2a6dd45, f6561eeb, 3f5d6a23: the cell items are joined with Arabic words (والزمن، والوزن، المستويات) so that Latin names and math spans do not merge into one left-to-right run; the first cells take their class nouns (نموذج DDPM، نموذج NCSN، طريقة EDM).
- f77f3b0c, 3b9a57ca: the ranges "$0.3$–$1.3$" etc. are written بما بين … و … in these body list items (style §15.7); the en dash is kept on the slides.
- e48d361a: "found" has the section as its subject in English; written لكننا وجدنا في :numref:, so that nothing has to agree with the printed prefix.
- cf2c37dc: the slide's "baseline recipe" is the body's "base", so both are الوصفة الأساسية rather than the lexicon's الوصفة المرجعية.
- 63d18fa7, 72f1b51a, 380353a1: "starvation / starving" is rendered حرمان (the lexicon keeps تحرم for "starve of data").
- e48d361a, ec06881c, 000ebe4f and the slides: "two seeds", "two grids", "both grids" are duals where the English spells the number out; b01a6590, 235bd789, b8b5e132: "2D" is ثنائي الأبعاد, so a number warning for 2 there is a false match.
- 4754eb46, 60be8586, c79081ca: the three design rules are imperatives in the body (اختر، ضع) and verbal nouns on the slide (اختيار، وضع), as style §15.3 says.
- 4b2b8d49: warning "hyperparameters → معلَمة فائقة" is a false match: the text has the plural معلَمات فائقة (style §2, §9.4).
- `18a3f227`: §8: eliminate explicit 1PL pronoun نحن calque
- `6a735f81`: §3.2: separate adjacent :exref: and :numref: tokens with Arabic word وانظر

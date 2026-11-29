# Notes on chapter_diffusion-models/design-space.md#u04 (claude fable-5.2 (medium), 2026-11-29 02:06 UTC)

- Glossary: log-SNR is لوغاريتم نسبة SNR and reconstruction term is مقدار إعادة البناء (ea86337d), as in units 1–3; glossary warnings for these two are deliberate.
- 23666b3c: "precisions" are inverse variances (مقلوب التباين, as image-diffusion.md decided), not the classification metric إحكام; a glossary warning for precision is a false match.
- ea86337d and others: "the true negative log-likelihood" is not the term "true negative" (سالب صحيح); false match.
- ea86337d: "such a sampler" is a way of drawing the steps $k$, not a diffusion sampler; translated أسلوب سحب. The verb before :citet: is singular and the following verb is dual (two authors).
- 4a91eff7: "takes $d$ forward-mode derivatives" is reordered within the sentence so that the code span `pf_nll` and the math span $d$ are separated by Arabic words; the order of the math spans is unchanged.
- 711539b9, ea86337d, 23666b3c: "two-step example" is the dual مثال الخطوتين.
- 063a1299: "Upsample" follows the lexicon's يكبّر بزيادة أخذ العينات.

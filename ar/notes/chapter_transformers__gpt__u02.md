# Notes on chapter_transformers/gpt.md#u02 (claude fable-5.2 (medium), 2026-11-27 23:53 UTC)

- 99c816e7: "0-block model" → نموذج بلا كتل (lexicon) and "1-block model" → النموذج ذو الكتلة الواحدة (style §6), so the checker may report the numbers 0 and 1 as missing.
- 99c816e7: the English "assign its largest diagonal entry to $x_{t+1} = x_t$" is loosely worded; translated as "its largest entry is the diagonal one, the case $x_{t+1} = x_t$".
- 2320b78c: "Two frontier axes" is written as a dual without the digit; "GQA ($32{:}8$ or $64{:}8$)" is written بنسبة … without the parentheses.
- 313df5ab, 003065c0: the code pairs in the first two cells are joined by a free-standing و (style §3.2).
- ed3b2023: the code span `gpt2` follows `124.4M` in parentheses so that the two code spans keep the English order.
- 7b9fd19b, 6e007488: table captions keep the leading colon of the source.
- b394b9f9, 6f4822f9: warning "tokens → رمز مميز" is a false match: the term is there in the accusative with tanwin (رمزًا مميزًا), required after 40 and 49.
- db030636, eafdc1b3: warning "numbers not found: 4" is a false match: the checker reads "4" out of "4.8M-parameter"; the translation has 4.8 مليون معلَمة.
- 99c816e7: warning "norm → معيار" is a false match: the term is there in the broken plural معايير (norms of the rows).
- `da1f1d7c`: Harmonize dated model cell with all other 6 rows of tab_modern-recipe ('لعام YYYY', §16.3)
- `0a8c9a1a`: Tighten slide title width (<= 720 px)
- `41a969fa`: Separate adjacent LTR code and math spans with standalone Arabic 'و' (§3.2/§3.3)

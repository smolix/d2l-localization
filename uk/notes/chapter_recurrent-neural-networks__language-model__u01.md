# Notes on chapter_recurrent-neural-networks/language-model.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 05:32 UTC)

- 7f06e922, 8ad9398e: The number of observed n-grams grows at most linearly with corpus length. The slide compares the number of possible n-grams with corpus size itself. The translation makes the comparison consistent with the body.
- 06fe742c: The slide says “joint density.” The translation follows the body and uses joint probability for discrete token sequences.
- dfa57feb: The body reports seven to twelve words as the typical longest copied span in a trigram sample. A pair with a single observed continuation determines one next word. The translation preserves that distinction.
- 3b9c2559, d5fef681: The ten-word list includes the verb form “was” and the conjunction “and.” The translation avoids treating the categories in the body as exhaustive.
- d5fef681: The ratio of 2,261 to 440 is approximately five.
- 2abafb50, 1370743d: The MLE ratio is zero for an unseen continuation of an observed context. The ratio is undefined after an unseen context. The joint probability already vanishes at the first unseen continuation.
- `ea0d00aa`: §6 plural number agreement in 1st-mention gloss
- `cf629f3b`: §5 ungrouped 4-digit integer 1024
- `7713d3dc`: §5 ungrouped 4-digit integer 1000
- `3a388259`: §6 remove added English gloss on slide
- `97c865eb`: §6 remove added English gloss on slide

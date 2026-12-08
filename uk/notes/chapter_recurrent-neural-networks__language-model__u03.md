# Notes on chapter_recurrent-neural-networks/language-model.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 05:32 UTC)

- c72f1753, 2e8c089b, 12388241: The gap prevents leakage through shared corpus positions. The constructor fits the BPE tokenizer on the whole text before splitting, so the gap does not prevent information sharing through the tokenizer.
- e5e99b0c: Shifting a row of X left gives the shared portion of X and Y. The last column of Y takes the ID of the next corpus token, as the constructor shows.
- 154381af, b5401de3, b845d8e2: The English titles and introduction mention leakage or window partitioning. The three questions cover Laplace smoothing, converting perplexity to bits per byte, and Kneser–Ney continuation counts. The translation follows the questions.
- b4347abb: The example shows the one-word context “ate” followed by a slot. The translation treats the unseen bigram as the completed pair, in line with the slide answer.
- 34b62cec: The factor of 50 is rounded from 4,316 divided by 87.
- e19b430c: The method discounts all nonzero counts, not just singletons. The formula, implementation, and absolute-discounting paragraph make that distinction.
- `ab398937`: §3 impersonal style in exercise without 1st-person plural 'ми'
- `79f73761`: §6 remove added English gloss in exercise
- `8242db42`: §6 remove added English gloss in exercise

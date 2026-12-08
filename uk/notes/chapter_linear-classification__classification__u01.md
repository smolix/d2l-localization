# Notes on chapter_linear-classification/classification.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 03:57 UTC)

- 5177f649: The protected formula rounds the accuracy to 95% using an equals sign. The prose identifies the rounding, and slide block 90f3dd51 gives the exact 94.95%.
- 4be2540d, 591bc0a4: Lowering the threshold cannot lower recall. Precision can increase or decrease, depending on which examples are added.
- 5d23e99b: “Sharpens underconfidence” refers to sharpening the distribution to counter underconfidence. Dividing by a positive temperature below one increases the maximum probability for a nonuniform prediction.
- d197867b, 0450a6a6, 542b9593: Independence from prevalence assumes fixed class-conditional input distributions. The same condition applies to the ROC AUC in 1f622393.
- 9a6aa76c, a9c4539b: Top-class calibration compares confidence with correctness. The population calibration identity in the slide is exact, and the empirical comparison is approximate. Top-class calibration alone does not establish calibration of the specific event probability used by a cost-sensitive threshold.
- 562bb15b: The prose includes the endpoint 1 in the final bin as in the main text and code. The protected interval formula uses right-open notation.
- e1319a8c, e1319a8c-2, 5abb9706: The one-parameter negative log-likelihood is convex in inverse temperature. The source formula in the summary still expresses the minimization in temperature.
- 3ce78fc4: Scaling by this temperature softens confidence. The ECE increase is the expected result for this model in the example. Its magnitude and direction depend on the bin statistics after scaling.
- `7a43f517`: §3 replace calqued filler 'і при цьому' with natural Ukrainian contrast 'хоча'
- `e532ec36`: §6 remove duplicate intra-file English glosses (1st mention at #14a27c94)
- `2dc8e637`: §7 remove conversational pronoun 'Наш' in slide_text
- `5d769cde`: §6/§7 remove English gloss in slide_text and tighten phrasing
- `817f3cb1`: §7 remove conversational pronoun 'Наша' in slide_text
- `7caab417`: §6/§7 keep acronym (NLL) without lowercase English gloss and use impersonal 3rd-person slide phrasing
- `d6457292`: §7 remove conversational pronoun 'нашому' / 'Припустімо' in slide_text
- `917f4e5b`: §7 remove conversational pronoun 'нашої' in slide_text

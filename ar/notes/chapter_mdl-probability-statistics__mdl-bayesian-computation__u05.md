# Notes on chapter_mdl-probability-statistics/mdl-bayesian-computation.md#u05 (claude fable-5.2 (medium), 2026-11-29 04:24 UTC)

- 2a594ba3: the :cite: stands after "تقدير مونت كارلو خشن" inside the clause, so that it neither touches the gloss parenthesis nor changes the order of the references.
- 4bcf8211, 9ca29cf6, 0793fe94, 8a485d4e: MCMC is written out in body text and in the body table (the page never glosses the acronym); slides keep MCMC.
- 11f74953: "held-out NLL" is written out (the page never introduces NLL); "sd" is written out.
- 5840c830, fcb38077: math spans that the English breaks across lines are copied with the same line breaks.
- c3417d5d: "in one dimension" has no digit in the English; "supremum 1" keeps its digit.
- 36facba3: "area of a grid cell" is خانة (geometric cell) and "seen in the grid cell" is خلية (the notebook cell).
- d2a43501, 9e36a305: these slide titles keep the page title الحوسبة البايزية; the chapter index wrote الحساب البايزي in a slide parenthesis (see problems reported by the translator).
- 4bcf8211: warning "traces" is a false match: trace plots (منحنيات التتبع, lexicon), not the matrix trace.
- 5840c830: warning "independence" is a false match: "independence sampler" is rendered خوارزمية أخذ العينات بالاقتراح المستقل (the proposal is independent of the current state), so the noun استقلال does not appear.
- `b69318d0`: Citations & RTL §9.1/§17.3: move :cite: to clause end after Arabic words to prevent touching parentheses ') (' with (:numref:); intentional ref reorder.
- `7397c8b0`: Fix PANDOC_LIST_XREF_WRAP lint issue: keep :exref: off the start of a list continuation line.
- `c17f3a86`: RTL BiDi §3.2: separate adjacent math and inline code runs with Arabic words.
- `2cfd0af2`: RTL BiDi §3.2: insert Arabic word between Latin acronym MAP and parenthesized math.
- `c947eb0e`: Orthography §3.3 & §4: keep attached conjunction و inside **…** emphasis markers and tighten nominal phrasing.

# Notes on chapter_computational-performance/performance-model.md#u02 (gemini gemini-4-neon (high), 2026-11-28 17:56 UTC)

- 656764b8: false-positive number warning (`numbers not found: 8192`): Greek dot-grouped `8.192.` sits immediately before the sentence-ending period, which prevents `_GROUP_DOT_RE` (`(?![\d.])`) from stripping the thousands dot; `8.192` is correct per el/style.md §6.
- 38133422: false-positive number warning (`numbers not found: 33`): English `33.6M` is parsed as `33` by `NUMBER_RE` (because `M` is in `_NUM_WORD`), whereas Greek prose renders `33.6M` as `33,6 εκατομμύρια` per el/style.md §6.
- `fd55bd6d`: Αφαίρεση περιττού αορίστου άρθρου σε επικεφαλίδα ενότητας (§1).
- `62f83cfc`: Αφαίρεση περιττού αορίστου άρθρου σε τίτλο διαφάνειας (§1).

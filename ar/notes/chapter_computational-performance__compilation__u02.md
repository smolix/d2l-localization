# Notes on chapter_computational-performance/compilation.md#u02 (claude fable-5.2 (medium), 2026-11-28 01:02 UTC)

- a478c077, 7fb6b456, f94069f3, 1f035f14: false glossary match; "trace(s)" is the compiler's tracing (التتبع، عملية تتبع، أخطاء تتبع) or a stack trace (أثر المكدس), not the trace of a matrix.
- 56479ab6: false glossary match; "your prediction" is what the reader predicts (توقعك, decisions log), not a model prediction (تنبؤ).
- e7515bd3: "versus 2 arrays" → مقابل مصفوفتين (dual, style §6), so the digit 2 is reported missing.
- f0114d27: "into 1 kernel" → في نواة واحدة (style §6); the read and write counts keep their digits because the sentence compares them.
- 70f26cee: "Limits of Compilation" → حدود التصريف, following the lexicon's حدود تصريف المخطط الحسابي rather than the قصور pattern of style §15.1.
- 1bd5f11e: "Consider a 60-layer network …" on a slide is a nominal lead-in (مثال: …), since slides take no نحن.
- 659f4fa9, b65fbe32, b65fbe32-2: a lead noun (التسريع، العلاقة) stands before a math span that opens the block or cell (style §15.2).
- Terms logged by other pages of this chapter while this page was translated differ in two places: performance-model.md has host dispatch (time) → (زمن) إرسال المضيف, this page writes (زمن) الإرسال من المضيف, as index.md does; multiple-gpus/index reserve خانة for a histogram bin and use سلة for a gradient bucket, this page uses خانة for a bucket of input shapes.
- `9111087b`: Enforce decisions.md ruling: enable -> تشغيل (تفعيل reserved exclusively for neural activation)
- `b71a7efd`: Verb-first MSA prose order instead of gerund-subject SVO calque
- `3a052097`: Tighten slide title to <= 59 chars (57 chars)

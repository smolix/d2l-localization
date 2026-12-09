# Notes on chapter_optimization/test-models.md#u01 (claude fable-5.2 (medium), 2026-11-27 22:17 UTC)

- c7ed911c: "advantage" is the plain word here (AdamW's smaller lead), rendered by the verb تتفوق … بقدر أقل; the glossary's RL term أفضلية does not apply. "margin" ("by a wide margin") → بفارق كبير, not the glossary's هامش.
- 0e93031e: "residual connection" is indefinite here (وصلة بواقٍ), and "$2$ causal attention heads" is written رؤوس انتباه سببي عددها $2$ to keep the math span.
- f8920a74, ab5bee45, 162a45a9, 841fe259: "2D" / "1D" → ثنائية الأبعاد / أحادية الأبعاد (style §6), so the digits are not in the Arabic.
- 6d311fc4: "after the first step" → بعد الخطوة الأولى and "within ten steps" → عشر خطوات, numbers in words as in the English.
- 4e0effa8: "clipping" on the slide → القص (the English has no "gradient").
- c1318232: the code span `train_steps` follows the math span $2{,}000$ in apposition (الحلقة … ذات $2{,}000$ خطوة، أي `train_steps`) to keep the token order of the English.
- c28894b8: the nested parenthesis of the example is resolved into a clause (فالمعدل … والمعدل …); "As we will see" → كما يتبين (slides have no نحن).
- 744a2a8b, 1a782340: table cells keep the digit with a singular noun (2 كتلة، 2 مرحلة، 2 طبقة) as style §6 asks for table cells.
- 1577e145, 162a45a9, c28894b8: re-applied to match the chapter index, logged while this unit was in work: "orthogonalization" → المعامدة (was تعميد).
- ac7179ca, e22848ec, 366e23cb: re-applied: "smoothed" → منعَّم, as on the chapter index (was الممهَّدة).
- 220a2215, 3c69060d: re-applied: "multi-seed" → متعددة البذور, as on the chapter index.
- f7919ea4, 4e0effa8, 4dfe1837: re-applied: "travel" → المسير (the index's ميزانية المسير), "sharpness edge" → حافة الحدة (as حافة الاستقرار), "steeper" → أحد (steep → حاد on the gd page).
- The brief of this unit is about 480 KB of decisions log; the log was searched for every term of this unit rather than read line by line.
- `259b797c`: Mark غير المدرَّب (§2) and use singular English gloss (landmark) (§5.4)
- `78c7f4d1`: Harmonize النمذجة اللغوية and mark غير المدرَّب (§2)
- `be732bd0`: Mark passive participle غير المدرَّب (§2)
- `54410060`: Mark passive participle غير مدرَّب (§2)
- `8dd29da3`: Start mixed table cell with Arabic word تدريب instead of LTR $2{,}000$ (§4.1)

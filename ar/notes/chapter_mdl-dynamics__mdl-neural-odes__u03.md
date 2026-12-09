# Notes on chapter_mdl-dynamics/mdl-neural-odes.md#u03 (claude opus-5.5 (high), 2026-11-29 05:47 UTC)

- Trajectory is خط سير throughout, per the chapter lexicon (u01 of this page used مسار; see the u02 note).
- Glossary 'trace' → أثر المصفوفة: most blocks carry أثر المصفوفة; a few use the short form الأثر / آثار المصفوفات after it (e.g. fb553e40 "تكاملًا لآثار المصفوفات").
- Glossary 'sampling error' → خطأ المعاينة: 913446d5 follows the binding lexicon line "sampling error → خطأ أخذ العينات".
- Glossary 'policy' → سياسة: f0b08144 and 913446d5 call the two probe policies سياسة, as in the English.
- Dropped digit 1 (style §6, one of a counted noun): acdd2a93 ("1D", "1-layer" → في بُعد واحد، من طبقة واحدة), 45690742 ("In 1D" → في بُعد واحد), d446f1bf and f671b1a5 ("1 VJP" → بجداء VJP واحد), 8d2cec5d ("1D path integral" → تكاملًا أحادي البعد).
- 94dfc910: the English prose "SD" is written out as الانحراف المعياري; the math $\text{SD} \propto 1/\sqrt{N}$ stays as is.
- Slides write ODE out (المعادلة التفاضلية العادية), as u01 of this page did, since no slide of the page introduces the acronym.
- baad29a4: "has replaced an $O(d^3)$ determinant by $d$ passes" → وضع أثر المصفوفة تمريرات عددها $d$ مكان محدد كلفته $O(d^3)$; Arabic "استبدل … بـ" is ambiguous about direction, so the two math spans swap places and the reorder warning is expected.
- `9f2ca7b2`: Preserve source math token order via classical الاستعاضة عن القديم بالجديد (clearing math-reorder warning)
- `5ed4ca9a`: Distinguish التنبؤ (predict) from التوقع (expectation)
- `5301bcce`: Use nominal maṣdar phrasing on Concept Check slide (§10.2)

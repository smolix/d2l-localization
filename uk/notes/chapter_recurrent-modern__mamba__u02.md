# Notes on chapter_recurrent-modern/mamba.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 06:26 UTC)

- 6a43e6bd, cb5123e9, 350b591a: Код обчислює частку за сумами норм внесків і ділить значення кожної кривої на її максимум. У 350b591a додано «до», бо вікна можуть перекриватися або виходити за кінець послідовності.
- dd011d86, cb5123e9, 094e1515, e7522159: Код ділить пік у вікні символу на внесок попереднього токена, який також може бути позначеним символом, і пропускає символи на першій позиції.
- 2a4d0b44, bd861032: `num_fillers` задає кількість позицій перед запитами. Частину цих позицій займають позначені символи.
- 0d92956e, f2045d14: Хибні попередження про число 4. «4-block» передано як «чотириблоковий» і «із чотирма блоками».
- f22b1e91: «Final forward states» — вихід прямого сканування для всіх позицій. `adjoint_scan` зберігає повний тензор станів, а не лише стан останньої позиції.
- a6c53d9c: Хибне попередження про число 1. «1-state» передано як «з одним станом».
- `b56096ab`: §9 unify parallel prefix scan / doubling scan terminology
- `986607fd`: §5 ungroup 4-digit integer per ДСТУ ISO 80000-1
- `72084a19`: §9 unify parallel prefix scan terminology across chapter
- `859ae12c`: §6 remove added English gloss on slide, keeping VJP; §7 nominal slide lead-in
- `86e36aea`: §7 concise nominal slide lead-in
- `323f8488`: §9 unify parallel prefix scan terminology across chapter

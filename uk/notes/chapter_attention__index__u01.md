# Notes on chapter_attention/index.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 06:00 UTC)

- 4bce203b, 7bce3df4. У джерелі «two-layer induction heads» позначає індукційні голови в контурах, що охоплюють два шари. Це уточнено за викладом у `what-attention-computes.md`.
- ba5609c8. Слайд називає ширину ядра й множник масштабування температурами та вживає «gradient saturation». У перекладі ширина ядра $\sigma$ регулює температуру, множник $1/\sqrt{d}$ діє як обернена температура, а насичення функції softmax веде до згасання градієнтів. Див. `queries-keys-values.md` і `attention-scoring.md`.
- 2e74e22e. У стовпці зіставлено дві різні метрики. Межа для однієї голови стосується відносної середньої квадратичної похибки, а результат для двох голів — відношення норм похибки й цілі, тобто кореня з цієї величини. Це розрізнення відновлено за означенням оцінки в `multihead-attention.md`.
- `bb504911`: §6: remove English gloss on slide cover; keep canonical Latin acronym GQA
- `4aaa32a2`: §6/§7: remove English gloss on slide and use parallel infinitives
- `68e80f47`: §6/§7: remove English gloss on slide and use parallel infinitive
- `d74f2d0e`: §6: remove added English gloss on slide; keep source unit FLOPs
- `c19c3523`: §2: spaced em dash in multi-person eponym
- `5bb5449d`: §7: impersonal slide prose instead of 1st-person plural
- `d443cbff`: §6: remove added English gloss in table cell
- `e6b7ec00`: §6: remove added English gloss in table cell
- `fd9600fe`: §7: concise parallel infinitives on slide

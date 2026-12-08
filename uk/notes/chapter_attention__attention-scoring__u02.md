# Notes on chapter_attention/attention-scoring.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 06:00 UTC)

- d0d9c4e6: як і в 8cc88e4e попереднього підрозділу, уточнено умову округлення експонент до нуля. Для повністю замаскованого рядка функція softmax сама дає рівномірні ваги, які зануляє окрема операція.
- 866a051d, 4372bdd8: через softmax з усіма скінченними оцінками ваги наближаються до матриці перестановки. Її ненульові позиції відтворюють максимуми рядків.
- 0f5d90b3: одинична дисперсія оцінок потребує умов, наведених у попередньому підрозділі. Масштабування усуває зростання дисперсії від ширини, але не гарантує відсутності насичення для довільних входів.
- `cc20a6ce`: §7: caption opens with a noun phrase without 1st-person verb
- `041d0186`: §3/§6: remove duplicate English gloss and replace calque 'Складемо в стек'
- `6e5479e4`: §7: 3rd-person descriptive prose in caption
- `aebfc18b`: §7: noun-phrase caption without 1st-person verb
- `497641d8`: §3/§7: replace calque 'Складемо в стек' and use impersonal slide prose
- `9f5cbd64`: §7: eliminate conversational pronoun 'нашого' and 1p verb on slide
- `0713de01`: §7: impersonal slide instruction instead of 2p imperative
- `4e94faa9`: §7: impersonal slide prose
- `5cdb4b26`: §7: eliminate pronoun 'ви' on Concept Check slide
- `d823655e`: §7: eliminate pronoun 'ми' and 1p verb on slide
- `74402cec`: §7: noun-phrase lead-in on slide
- `e82be382`: §7: concise noun phrase on Summary slide

# Notes on chapter_generative-adversarial-networks/adversarial-losses.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- 77c406fa: ширина ядра задає характерний масштаб, на якому градієнт MMD ще помітний. Для гауссівського ядра він може бути ненульовим і поза цим масштабом.
- b5b7d8b0: хибне попередження про число 1. «Першого порядку» передає числовий індекс у «Wasserstein-1». У перекладі уточнено, що одиничний нахил стосується розглянутого раніше прикладу зі зсувом розподілу. Для довільних розподілів одиничну норму градієнта пов’язують з оптимальними транспортними променями.
- 0463b050: нульова похибка модулів DFT за різних фаз передбачає, що інші параметри синусоїди збережено. У перекладі уточнено, що йдеться про саму зміну фази.
- 46b71a03: у стовпці обмежень «spectral norm» означає спектральну нормалізацію, описану в підрозділі про змагальні цільові функції.
- `6f0e4e44`: Remove duplicate '(adversarial critic)' gloss (§6), replace clunky 'критик змагальної моделі', and tighten 'вхідним даним' -> 'входи'
- `1481ad4d`: Remove duplicate English gloss in body prose (style.md §6); Use concise 'змагальний критик' for EN 'adversarial critic'
- `b3aa28dc`: Remove forbidden English gloss in exercise (style.md §6)
- `66b6e921`: Remove forbidden English gloss in exercise while keeping acronym IMLE and citation (style.md §6)
- `8ff341bf`: Remove forbidden English gloss in exercise while keeping acronym DDO (style.md §6)

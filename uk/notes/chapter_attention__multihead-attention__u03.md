# Notes on chapter_attention/multihead-attention.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 06:00 UTC)

- eb00465c: матриця змішування оборотна для кожного $\epsilon > 0$, як і сказано в джерелі. Функція softmax зі скінченними вхідними оцінками може дати такі ваги лише за $0 < \epsilon < 0.5$. Усі значення з досліду належать до цього інтервалу.
- a3a272ee: у перекладі явно вказано умову кратності з реалізації, на яку спирається доведення достатності. За цієї умови на кожну спільну голову припадають принаймні дві голови запитів.
- `f62bba76`: §6: remove added English gloss in exercise
- `2bd25bf1`: §6: remove added English gloss in exercise
- `88289fc0`: §6: remove added English gloss in exercise
- `9c826093`: §6: remove added English gloss in exercise

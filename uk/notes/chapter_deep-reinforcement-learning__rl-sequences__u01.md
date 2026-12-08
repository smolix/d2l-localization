# Notes on chapter_deep-reinforcement-learning/rl-sequences.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 71ab46fe, 082db8d0: «Unbiased response weight» означає, що з цією вагою отримуємо незміщену оцінку градієнта.
- ddbe60d4: Потокенний штраф додається до кінцевої винагороди, яка залишається на останньому кроці.
- 79154003: У джерелі «prevent reward hacking» суперечить висновку 8bb2591d. Штраф стримує використання лазівки, і цей зміст передано в перекладі.
- 926baf0f: Пряма перевірка усуває похибку апроксимації навченою моделлю винагороди. Лазівка в специфікації перевірки залишається окремим джерелом похибки.
- 8fb7e482: На порозі $\beta \approx 0.16$ ухильна відповідь має половину всієї ймовірнісної маси. Нижче цього порога її частка перевищує половину.
- 2dedb715: Порівняння з експоненційно перезваженим оптимумом стосується додатних температур. У коді рядок для нульової температури не має показників оптимуму.
- 1688c393: У джерелі множник $11\times$ приписано дисперсії градієнта. Код і абзац 3ae87441 показують, що це відношення дисперсії ваги відповіді до дисперсії переваги першого токена ($0.0099/0.0009$). У перекладі множник стосується ваги.
- `4eda153a`: Added missing closing comma after participial phrase 'зроблених людьми,'.
- `fa5adcef`: Refined glosses, cross-references, and Ukrainian grammar per style.md §§1–10.
- `1cc56631`: Refined glosses, cross-references, and Ukrainian grammar per style.md §§1–10.
- `ad39b937`: Refined glosses, cross-references, and Ukrainian grammar per style.md §§1–10.
- `bfd12af4`: Rewrote conversational imperative 'Порівняймо' on slide (§7).
- `fb598265`: Rewrote conversational imperative 'Порівняймо' into noun phrase on slide (§7).
- `a0a2e01f`: Resolved l10n glossary warning ('навчання з підкріпленням') and harmonized replay buffer terminology.

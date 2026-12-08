# Notes on chapter_deep-reinforcement-learning/model-based.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 012c49bc: В англійському «loses $-247$» знак відповідає оцінці. Ідеться про оцінку $-247$, тобто про втрату 247 балів.
- 76c88157: «Re-plan from scratch» означає, що пошук повторюють із нового фактичного стану. Як показує блок 1d047627, початковим наближенням для нового пошуку є зсунутий попередній план.
- bef7598e: Слайд називає $\approx -170$ верхньою межею, хоча в тому самому блоці наведено результат $-165$. За блоком 9b123c58 це орієнтир для доброго контролера на десяти початкових станах.
- b5474f30: «Amortizing planning» описує перенесення обчислювальних витрат на етап навчання. У SAC актор вивчає стратегію за допомогою критиків, тож передбачення динаміки й пошук послідовностей йому не потрібні.
- `47f308e4`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `3fe68179`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `15ef39a8`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `62400eca`: Removed conversational pronoun 'Ми' on slide (§7).

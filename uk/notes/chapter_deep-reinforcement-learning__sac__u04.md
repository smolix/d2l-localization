# Notes on chapter_deep-reinforcement-learning/sac.md#u04 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- 26768077, c817f4b7, b12ed616, d96b3565: Код книжки задає три початкові значення генератора. Текст наводить також результати для двадцяти запусків. Збережено заявлені в джерелі числа.
- 235802e8, 77760a16, 03df6812, 7d15b2bb: «Mean action» передано як дію за перетвореним гауссівським середнім відповідно до реалізації act_greedy.
- bba4361e: За умовою t >= warmup код включає оновлення на 1 000-му кроці, тож точні числа оновлень становлять 30 010 і 19 001. У тексті наведено округлені числа.
- 0ed24a86: Критик оцінює умовне математичне сподівання. Код підсумовує 200 доданків з індексами 0–199 і включає ентропійний доданок із нульовим індексом окремо від величини, яку передбачає критик.
- 0d4228ff: Пояснення спаду узгоджено з абзацом 26768077, де воно є гіпотезою. Штраф 9,9 стосується нерухомого маятника точно внизу.
- 2ef729ed: Слайд повідомляє про завищення оцінки одним критиком «майже в усіх» запусках, а абзац c817f4b7 — «у більшості». Переклад слайда узгоджено з обережнішим твердженням у прозі.
- 7d15b2bb: У заголовку слайда йдеться про нульові втрати, але далі зазначено втрати приблизно до десяти балів. У перекладі заголовок узгоджено з цією межею.
- aad6789f: Десятикратне масштабування оптимальної температури стосується точної задачі з обмеженням на ентропію. Незмінна форма градієнта сама по собі не гарантує збіжності процедури навчання до масштабованого оптимуму.
- a69fac6c: Вираз дорівнює нулю через округлення гіперболічного тангенса до одиниці у float32. Це не вихід за нижню межу діапазону під час віднімання.
- `cd024928`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `f5188bbd`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `a9884e84`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.
- `6d78db23`: Rewrote conversational imperative 'Порівняймо' into concise slide prose (§7).
- `29bcd7d9`: Removed conversational pronoun 'ви' on slide (§7).
- `a43955d3`: Rewrote 2nd-person verbs into impersonal mathematical phrasing on slide (§7).
- `a1fcfdf0`: Rewrote 2nd-person verb into infinitive on slide (§7).
- `f67053a0`: Streamlined slide phrasing with impersonal infinitive (§7).
- `b0e32c95`: Harmonized Deep RL terminology and/or §5 4-digit number formatting.

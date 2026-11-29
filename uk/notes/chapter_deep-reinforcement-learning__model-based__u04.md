# Notes on chapter_deep-reinforcement-learning/model-based.md#u04 (codex gpt-6.2-sol (medium), 2026-11-29 07:17 UTC)

- da6d42b2: У наведеній реалізації `mpc_run` не має аргументу для горизонту. Для порівняння горизонт слід передати до `mpc` і під час оцінювання, і під час збирання епізодів.

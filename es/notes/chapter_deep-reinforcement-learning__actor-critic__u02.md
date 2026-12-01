# Notes on chapter_deep-reinforcement-learning/actor-critic.md#u02 (gemini gemini-4-neon (medium), 2026-12-01 07:43 UTC)

- `b092719b`: `score` refers to the score function $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (*score* per `es/style.md` §3.3 and §9.1), not a rating (*puntuación*).
- `b092719b`: `workers` refers to asynchronous A3C worker processes (*procesos trabajadores*), not data-loader workers (*proceso de carga* in `es/decisions.md`).

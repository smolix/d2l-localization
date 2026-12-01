# Notes on chapter_deep-reinforcement-learning/ppo.md#u01 (gemini gemini-4-neon (medium), 2026-12-01 07:43 UTC)

- Glossary conflict (`proximal policy optimization (PPO)`): `es/style.md` §3.1 explicitly keeps `Proximal Policy Optimization` in English as the algorithm name, whereas the glossary has `proposed` term `optimización proximal de políticas`. Kept `Proximal Policy Optimization` in English in blocks `ce329911`, `c14d7554`, `345d6ff1`, and `8437012b`.
- False-positive glossary match (`score` → `puntuación`): in blocks `69ba2222`, `501820c4`, and `d03d0cca`, `score` denotes the score function $\nabla_\theta \log \pi_\theta(a \mid s)$, so `score` is used per `es/style.md` §3.3 and §9.1.

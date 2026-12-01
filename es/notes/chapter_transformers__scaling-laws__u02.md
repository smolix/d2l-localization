# Notes on chapter_transformers/scaling-laws.md#u02 (codex gpt-6.2-astra (low))

- ac4cdbb6 — Falso positivo de «dense  -layer → capa densa». En «a dense $L$-layer Transformer», «dense» califica a «Transformer» y «$L$-layer» indica el número de capas. «Un Transformer denso de $L$ capas» conserva ambos modificadores.
- 517384ad — «Causal symmetry» alude a la estructura triangular de la máscara causal, que permite omitir bloques enmascarados de la matriz de atención. La pregunta final deja implícito qué convención usar. El umbral es $T^* = 12d$ si se omiten esos bloques y $T^* = 6d$ si se calculan.
Los títulos de GPT facilitados como contexto carecen de ancla en esta unidad. Para mantener la continuidad con la introducción, corresponden «La configuración moderna» y «La configuración moderna de los LLM de pesos abiertos».
El título de la diapositiva de MoE sobre las configuraciones de expertos también carece de ancla en esta unidad. «Configuraciones de expertos en modelos MoE de vanguardia de pesos abiertos» recoge los modificadores fijados.

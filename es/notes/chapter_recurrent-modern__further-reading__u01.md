# Notes on chapter_recurrent-modern/further-reading.md#u01 (codex gpt-6.2-astra (low), 2026-12-01 03:53 UTC)

- aa35300a: «8000 millones» expresa la misma cantidad que «8B».
- 0d2fecc1: «entre 3000 y 5000 millones» conserva los dos extremos del intervalo «3B–5B».
- b73440ae, 2ccd6ad0, 471ed40c: «recall» se refiere a recuperar información de la memoria. «Exhaustividad» corresponde a la métrica de clasificación.
- f8e23517: «precision» alude a la precisión numérica. La expresión «strictly in $[0, 1]$» deja ambiguo si se incluyen los extremos. Se conserva el intervalo cerrado que figura en la fórmula. El ejemplo de la reflexión exacta toma $\beta_t = 2$ como caso límite del intervalo abierto $\beta_t \in (0, 2)$.
- 663c5fb6: «head» designa una cabeza de Mamba que comparte un factor de decaimiento. Las entradas «cabezal» del léxico corresponden al clasificador y al detector.
- 471ed40c: «kernels de Triton» designa rutinas de GPU. «Núcleo» corresponde al sentido convolucional de 7f7109f7 y f884f3ad.

# Notes on chapter_reinforcement-learning/policy-gradient.md#u01 (codex gpt-6.2-astra (low))

- 3d1e860b y e2aebfbd: La afirmación sobre el argmax se refiere a la elección entre acciones discretas. Una política determinista con acciones continuas puede variar de forma suave.
- 8b503aba: Se explicita que el argumento de la terminación se aplica al lago. La política softmax da probabilidad positiva a cada acción, pero la posibilidad de llegar a un estado terminal también depende de la dinámica del entorno.
- 707b56f1: El aumento que describe el original corresponde a la contribución individual al paso de ascenso. La actualización agregada puede reducir la probabilidad de una acción muestreada por efecto de los términos de otras acciones del mismo estado. La esperanza indicada corresponde a cada sumando del promedio sobre trayectorias.
- 25cd73a9: Una coincidencia del verificador con «draw → realización aleatoria» sería un falso positivo. Aquí «draws» significa «muestra» y se refiere a la figura.
- d061d047: Una coincidencia del verificador con «return → retorno» o «return → rendimiento» sería un falso positivo. Aquí «returns» introduce el valor que toma la estimación en cada caso.
- ba65204a, e1f13b10, 8b503aba, 4a3306a9, 3095db29, 707b56f1, 25cd73a9, 74d22bcc, 99fa7700, 5be8ce5e y f69a7b68: Una alerta que exija «puntuación» sería un falso positivo. En estos bloques, «score» designa el gradiente de una log-probabilidad respecto a un parámetro de la política, para el que la página fija «score» o «función score».
- 74d22bcc. Se explicita la suma de las contribuciones de cada trayectoria. La ausencia de sesgo se refiere a esa suma ponderada.
- 707b56f1. El término del score actúa sobre las preferencias. El efecto final sobre las probabilidades depende de la función softmax y de las demás contribuciones al paso.

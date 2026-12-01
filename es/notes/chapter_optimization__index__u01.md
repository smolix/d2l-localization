# Notes on chapter_optimization/index.md#u01 (codex gpt-6.2-astra (low))

- 20853ff6: Se aplica la entrada vinculante «superficie de la función de pérdida» para «loss surface». El glosario también recoge «loss surface» como variante de «loss landscape» y propone «paisaje de la función de pérdida».
- 7f987165: «Reach the minimum» se interpreta como llegada a su entorno. Con gradientes ruidosos y un tamaño de paso constante, los puntos fluctúan alrededor del mínimo y pueden hacerlo sin alcanzarlo exactamente.
- 52fc5741: Falso positivo de «batch size». «Tamaño crítico del lote» traduce el compuesto «critical batch size» y «tamaño de los minilotes» recoge la mención posterior a «larger minibatches».
- 544e580a: Falso positivo de «batch size». La diapositiva usa el compuesto «critical batch size», traducido como «tamaño crítico del lote».
- b9b351be: El límite estricto de la tasa implica una reducción inferior al 10 % por paso. El recuento de 47 pasos depende de la tasa elegida y se conserva como figura en el original.
- d4d47dfd: El original omite qué magnitud debe quedar por debajo de $2/\eta_0$. La traducción explicita la curvatura según la condición de estabilidad de 6dc634f1.
- 6dc634f1: El original no identifica qué se cuenta en «count landmarks» ni qué estadístico se multiplica por tres para fijar los umbrales. Se conserva esa generalidad.
- 46a6adb8: El original deja implícita la magnitud a la que se aplica $O(\sqrt{\kappa})$. La traducción conserva la expresión sin asignarle una unidad.
- 4f271e46: Falso positivo de «batch size». La diapositiva usa el compuesto «critical batch size», traducido como «tamaño crítico del lote».
- 70b0b512: Falso positivo de «batch size». La diapositiva usa el compuesto «critical batch size», traducido como «tamaño crítico del lote».
- 6dc634f1. El título «Multi-Seed Spread and the 3× Significance Threshold» de Dos modelos de prueba identifica la dispersión entre semillas como referencia del umbral.
- 80315afc y 46a6adb8. Conviene cotejar la convención de signos con la derivación de Muon. El primer bloque presenta el producto ortogonalizado y el segundo muestra la actualización con el signo menos y la tasa de aprendizaje.
- 4f271e46. El original rotula la fórmula de la escala del ruido del gradiente como «critical batch size». La sección Tamaño del lote distingue ambas magnitudes. Conviene precisar en el original si aquí se usa la escala del ruido como estimación del tamaño crítico.

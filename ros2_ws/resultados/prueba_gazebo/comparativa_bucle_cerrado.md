# Evaluación comparativa en bucle cerrado

| Escenario | Controlador | Tramos | Éxito (IC 95 %) | Colisiones | Paradas seg. | Tiempo (s) | Longitud (m) | Eficiencia | Dist. mín. (m) | Inferencia (ms) | MAE sombra v / w |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pasillo_giro | nav2 | 2 | 100 % (34 %–100 %) | 0 (0 tramos) | 0 | 41.7 ± 21.5 | 10.57 ± 5.86 | 0.96 | 1.66 | 1.33 | 0.040 / 0.109 |
| pasillo_giro | cnn_lidar_camara | 2 | 100 % (34 %–100 %) | 0 (0 tramos) | 0 | 35.8 ± 21.2 | 10.48 ± 6.02 | 0.97 | 1.58 | 14.65 | - |
| pasillo_giro | mlp_lidar | 2 | 100 % (34 %–100 %) | 0 (0 tramos) | 0 | 35.7 ± 20.6 | 10.45 ± 5.76 | 0.97 | 1.61 | 1.04 | - |

Tiempo, longitud y eficiencia: media ± desviación sobre los tramos con éxito. "Paradas seg.": veces que la capa de seguridad detuvo el avance por un obstáculo (casi colisiones). "MAE sombra": error de la política frente a Nav2 mientras conduce Nav2 (misma etiqueta que el dataset).

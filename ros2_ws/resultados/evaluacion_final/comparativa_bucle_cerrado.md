# Evaluación comparativa en bucle cerrado

| Escenario | Controlador | Tramos | Éxito (IC 95 %) | Colisiones | Paradas seg. | Tiempo (s) | Longitud (m) | Eficiencia | Dist. mín. (m) | Inferencia (ms) | MAE sombra v / w |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no_visto | nav2 | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 28.5 ± 4.6 | 7.19 ± 1.35 | 1.00 | 1.92 | 1.08 | 0.020 / 0.065 |
| no_visto | cnn_lidar_camara | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 24.5 ± 5.9 | 7.10 ± 1.48 | 1.00 | 2.13 | 12.00 | - |
| no_visto | mlp_lidar | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 24.7 ± 5.7 | 7.04 ± 1.41 | 1.00 | 2.08 | 1.00 | - |
| obstaculos | nav2 | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 42.2 ± 16.5 | 10.72 ± 4.46 | 0.94 | 0.49 | 1.06 | 0.037 / 0.110 |
| obstaculos | cnn_lidar_camara | 6 | 50 % (19 %–81 %) | 0 (0 tramos) | 2 | 20.7 ± 0.3 | 6.21 ± 0.06 | 0.98 | 0.42 | 11.74 | - |
| obstaculos | mlp_lidar | 6 | 50 % (19 %–81 %) | 0 (0 tramos) | 11 | 20.7 ± 0.6 | 6.22 ± 0.16 | 0.98 | 0.42 | 0.99 | - |
| pasillo_giro | nav2 | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 41.9 ± 16.7 | 10.62 ± 4.55 | 0.96 | 1.55 | 1.06 | 0.036 / 0.108 |
| pasillo_giro | cnn_lidar_camara | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 35.9 ± 16.4 | 10.49 ± 4.64 | 0.96 | 1.52 | 11.78 | - |
| pasillo_giro | mlp_lidar | 6 | 100 % (61 %–100 %) | 0 (0 tramos) | 0 | 35.5 ± 16.4 | 10.34 ± 4.58 | 0.97 | 1.67 | 1.00 | - |

Tiempo, longitud y eficiencia: media ± desviación sobre los tramos con éxito. "Paradas seg.": veces que la capa de seguridad detuvo el avance por un obstáculo (casi colisiones). "MAE sombra": error de la política frente a Nav2 mientras conduce Nav2 (misma etiqueta que el dataset).

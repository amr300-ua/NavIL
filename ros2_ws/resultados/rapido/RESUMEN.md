# NavIL — resultados (modo rapido)

Carpeta: `/home/developer/ros2_ws/resultados/rapido`

## Tests por paquete

| Paquete | Resultado |
|---|---|
| il_control | ✅ 67 passed |
| il_data | ✅ 21 passed |
| il_policy | ✅ 43 passed |
| navil_expert | ✅ 40 passed, 1 skipped, 22 warnings |

## Evaluación offline en test (un modelo)

MAE en m/s (v) y rad/s (w); *ref.* = MAE de predecir siempre la media.

| Modelo | Muestras | MAE v | ref. v | MAE w | ref. w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|
| rapido/ciclo1_mlp | 5417 | 0.008 | 0.064 | 0.039 | 0.142 | 0.903 | 0.972 | 0.17 |
| rapido/ciclo3_camara/cnn | 1748 | 0.024 | 0.054 | 0.113 | 0.184 | 0.719 | 0.824 | 2.55 |
| rapido/ciclo3_camara/cnn_camara | 1748 | 0.018 | 0.054 | 0.158 | 0.184 | 0.299 | 0.795 | 1.81 |
| rapido/ciclo3_camara/mlp_v2 | 1748 | 0.026 | 0.054 | 0.092 | 0.184 | 0.786 | 0.905 | 0.21 |
| models/ciclo2_mlp | 3223 | 0.070 | 0.104 | 0.130 | 0.129 | 0.037 | 0.692 | 0.80 |
| models/ciclo3_camara/cnn | 3223 | 0.100 | 0.104 | 0.148 | 0.129 | -0.069 | 0.542 | 2.97 |
| models/ciclo3_camara/cnn_camara | 3223 | 0.098 | 0.104 | 0.136 | 0.129 | 0.032 | 0.653 | 3.20 |
| models/ciclo3_camara/mlp_v2 | 3223 | 0.070 | 0.104 | 0.130 | 0.129 | 0.037 | 0.692 | 0.18 |

## Comparación MLP vs CNN con cámara (ciclo 3, mismo test)

**rapido/ciclo3_camara**

| Modelo | Arq. | Cámara | LiDAR | Parámetros | MAE v | MAE w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|---|
| mlp_v2 | mlp | no | sí | 36802 | 0.026 | 0.092 | 0.786 | 0.905 | 0.26 |
| cnn | cnn | sí | sí | 255586 | 0.024 | 0.113 | 0.719 | 0.824 | 2.08 |
| cnn_camara | cnn | sí | no | 244066 | 0.018 | 0.158 | 0.299 | 0.795 | 2.72 |

**models/ciclo3_camara**

| Modelo | Arq. | Cámara | LiDAR | Parámetros | MAE v | MAE w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|---|
| mlp_v2 | mlp | no | sí | 36802 | 0.070 | 0.130 | 0.037 | 0.692 | 0.18 |
| cnn | cnn | sí | sí | 255586 | 0.100 | 0.148 | -0.069 | 0.542 | 2.92 |
| cnn_camara | cnn | sí | no | 244066 | 0.098 | 0.136 | 0.032 | 0.653 | 2.69 |

**models/ciclo4_rectas_giros**

| Modelo | Arq. | Cámara | LiDAR | Parámetros | MAE v | MAE w | R² w | Acierto signo w | Latencia (ms) |
|---|---|---|---|---|---|---|---|---|---|
| mlp | mlp | no | sí | 36930 | 0.022 | 0.061 | 0.478 | 0.783 | 0.29 |
| cnn | cnn | sí | sí | 255714 | 0.026 | 0.066 | 0.462 | 0.767 | 3.42 |

## Experimentos finales: validación cruzada por episodios (ciclo 4)

**rapido/ciclo4_final**

| Variante | Particiones | MAE v | MAE w | R² w | Acierto signo w | ref. MAE w |
|---|---|---|---|---|---|---|
| objetivo_final/mlp_ciclo3 | 3 | 0.037 ± 0.004 | 0.124 ± 0.018 | 0.537 | 0.854 | 0.133 |
| objetivo_final/mlp_sincos | 3 | 0.029 ± 0.000 | 0.109 ± 0.018 | 0.581 | 0.868 | 0.133 |
| objetivo_final/mlp_sincos_sin_atras | 3 | 0.029 ± 0.000 | 0.109 ± 0.018 | 0.581 | 0.868 | 0.133 |
| subobjetivo/mlp_ciclo3 | 3 | 0.035 ± 0.004 | 0.130 ± 0.020 | 0.492 | 0.852 | 0.133 |
| subobjetivo/mlp_sincos | 3 | 0.027 ± 0.002 | 0.109 ± 0.018 | 0.553 | 0.861 | 0.133 |
| subobjetivo/mlp_sincos_sin_atras | 3 | 0.027 ± 0.002 | 0.109 ± 0.018 | 0.553 | 0.861 | 0.133 |

Gráfica: `rapido/ciclo4_final/crossval.png`

## Navegación en bucle cerrado (il_control)

Tiempo, longitud y eficiencia se promedian solo sobre episodios con éxito.

| Ejecución | Controlador | Política | Episodios | Éxito | Colisiones | Paradas seguridad | Tiempo (s) | Longitud (m) | Eficiencia | Inferencia (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| stub_expert | expert | experto | 8 | 1.00 | 0 | 0 | 23.1 | 5.49 | 1.00 | 0.33 |
| stub_policy | policy | il_policy:ciclo1_mlp/best.pt | 8 | 1.00 | 0 | 0 | 19.7 | 5.48 | 0.99 | 0.86 |

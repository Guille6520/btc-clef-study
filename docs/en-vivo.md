# Registro en vivo de Clef sobre BTC

Generado automáticamente el 2026-12-21 06:03 UTC por la Lambda del registro en vivo (ver [`live_aws/`](../live_aws/README.md)). Modelo **clef-flash**; mismo estado, mismas preguntas y mismas versiones que el backtest, guardado con `source = live`. Cada hora se pregunta por la última vela cerrada; nada de esto pudo estar en los datos de entrenamiento de Clef.

| Conjunto | Llamadas en vivo | Con resultado conocido | Primera vela | Última vela |
|---|---:|---:|---|---|
| `tpsl` | 223 | 198 | 2026-12-11 23:00:00 | 2026-12-21 05:00:00 |
| `dir` | 223 | 198 | 2026-12-11 23:00:00 | 2026-12-21 05:00:00 |

> El resultado de cada llamada se conoce 25 horas después. Con pocos cientos de llamadas las métricas son sobre todo ruido: no hay que sacar conclusiones hasta que los intervalos se estrechen.

## TP antes que SL (`tpsl`)

```text
=== BTC | modelo clef-flash | SL 1.5 ATR, TP 3.0 ATR, 24h | 2026-12-11 23:00:00 -> 2026-12-20 04:00:00 | 198 velas ===
Coste ida y vuelta supuesto: 0.1100% del nominal + funding real

--- LONG ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.192   P media de Clef: 0.265
Brier Clef: 0.2151  (tasa base constante: 0.1551)  LogLoss: 0.6364  AUC: 0.4020
Calibración (¿cuando dice X%, acierta X%?):
             n  p_media  acierto_real
bin                                  
[0.0, 0.2)  99    0.105         0.202
[0.2, 0.3)  14    0.237         0.286
[0.3, 0.4)  30    0.349         0.367
[0.4, 0.5)  23    0.451         0.130
[0.5, 0.6)  24    0.533         0.000
[0.6, 0.7)   7    0.628         0.000
[0.7, 0.8)   1    0.756         0.000

--- SHORT ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.394   P media de Clef: 0.374
Brier Clef: 0.2559  (tasa base constante: 0.2388)  LogLoss: 0.7228  AUC: 0.5645
Calibración (¿cuando dice X%, acierta X%?):
             n  p_media  acierto_real
bin                                  
[0.0, 0.2)  55    0.158         0.364
[0.2, 0.3)  44    0.237         0.227
[0.3, 0.4)  16    0.343         0.500
[0.4, 0.5)  18    0.446         0.389
[0.5, 0.6)  25    0.555         0.640
[0.6, 0.7)  26    0.658         0.500
[0.7, 0.8)  14    0.743         0.286

=== SIMULACIÓN (una posición a la vez, costes y funding incluidos) ===
[caso pesimista para velas ambiguas]
 umbral  n  media_R  suma_R   win    pf  max_dd_R   IC90_mediaR  p_perm
   0.25 18    0.041   0.731 0.444 1.068     3.179 [-0.19, 0.55]   0.250
   0.30 18    0.052   0.938 0.444 1.087     3.179 [-0.19, 0.53]   0.280
   0.35 20   -0.020  -0.401 0.400 0.969     4.640 [-0.34, 0.34]   0.360
   0.40 19   -0.137  -2.596 0.316 0.799     6.831 [-0.54, 0.35]   0.540
   0.45 16    0.013   0.211 0.375 1.022     4.684 [-0.44, 0.53]   0.375
   0.50 17   -0.026  -0.436 0.353 0.960     4.686 [-0.36, 0.44]   0.445
   0.60 11    0.100   1.097 0.364 1.166     3.554 [-0.44, 0.84]   0.415

Referencias sin Clef (todas las velas, sin filtro, solapadas; solo para contexto):
  siempre largo: media -0.350 R | siempre corto: media +0.261 R

NOTA: p_perm = fracción de barajados aleatorios con media >= la real. Si es grande, es compatible con suerte.
NOTA: con pocas operaciones los IC son anchos; no concluyas con n < ~100 por umbral.
```

## Dirección a 24 h (`dir`)

```text
=== BTC | modelo clef-flash | PREGUNTA DIRECCIONAL: ¿precio a 24h > entrada? | 2026-12-11 23:00:00 -> 2026-12-20 04:00:00 | 198 velas ===

tasa base (sube): 0.369   P media de Clef: 0.406
Brier Clef: 0.3661  (constante: 0.2328)  LogLoss: 1.0227  AUC: 0.3716
Correlación de rangos P(sube) vs retorno a 24h (en ATR): -0.1239  (±0.139 ~95% si fuera azar)
Calibración (¿cuando dice X%, sube X%?):
              n  p_media  acierto_real
bin                                   
[0.0, 0.3)   94    0.132         0.383
[0.3, 0.4)   12    0.347         0.667
[0.4, 0.45)   3    0.425         0.667
[0.45, 0.5)   5    0.469         0.800
[0.5, 0.55)   6    0.527         0.333
[0.55, 0.6)   6    0.574         0.667
[0.6, 0.7)   21    0.651         0.381
[0.7, 1.0)   51    0.782         0.176

--- Operar el signo (largo si P>0,5, corto si P<0,5), en unidades de ATR ---
Coste ida y vuelta medio ≈ 0.118 ATR (supuesto 0.11% del nominal)
 |P-0.5|>=   n  aciertos  media_bruta_ATR  media_neta_ATR       IC90_neta
      0.00 198     0.439           -0.041          -0.159 [-0.529, 0.210]
      0.03 194     0.448           -0.017          -0.135 [-0.510, 0.241]
      0.05 187     0.449            0.002          -0.116 [-0.503, 0.271]
      0.10 178     0.444           -0.005          -0.123 [-0.526, 0.280]
      0.15 160     0.444           -0.015          -0.132 [-0.573, 0.309]
      0.20 145     0.462            0.033          -0.085 [-0.563, 0.394]

NOTA: muestra aleatoria y dispersa, así que cada fila es casi independiente; el IC es aproximado.
NOTA: un edge real debería tener AUC claramente > 0,5, correlación fuera de ±(1,96/√n) y media neta > 0 con IC por encima de 0.
```

# Registro en vivo de Clef sobre BTC

Generado automáticamente el 2026-12-28 06:03 UTC por la Lambda del registro en vivo (ver [`live_aws/`](../live_aws/README.md)). Modelo **clef-flash**; mismo estado, mismas preguntas y mismas versiones que el backtest, guardado con `source = live`. Cada hora se pregunta por la última vela cerrada; nada de esto pudo estar en los datos de entrenamiento de Clef.

| Conjunto | Llamadas en vivo | Con resultado conocido | Primera vela | Última vela |
|---|---:|---:|---|---|
| `tpsl` | 391 | 366 | 2026-12-11 23:00:00 | 2026-12-28 05:00:00 |
| `dir` | 391 | 366 | 2026-12-11 23:00:00 | 2026-12-28 05:00:00 |

> El resultado de cada llamada se conoce 25 horas después. Con pocos cientos de llamadas las métricas son sobre todo ruido: no hay que sacar conclusiones hasta que los intervalos se estrechen.

## TP antes que SL (`tpsl`)

```text
=== BTC | modelo clef-flash | SL 1.5 ATR, TP 3.0 ATR, 24h | 2026-12-11 23:00:00 -> 2026-12-27 04:00:00 | 366 velas ===
Coste ida y vuelta supuesto: 0.1100% del nominal + funding real

--- LONG ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.276   P media de Clef: 0.284
Brier Clef: 0.2486  (tasa base constante: 0.1998)  LogLoss: 0.7175  AUC: 0.4601
Calibración (¿cuando dice X%, acierta X%?):
              n  p_media  acierto_real
bin                                   
[0.0, 0.2)  169    0.114         0.290
[0.2, 0.3)   35    0.240         0.314
[0.3, 0.4)   48    0.350         0.375
[0.4, 0.5)   50    0.454         0.240
[0.5, 0.6)   44    0.536         0.205
[0.6, 0.7)   17    0.643         0.118
[0.7, 0.8)    3    0.744         0.000

--- SHORT ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.276   P media de Clef: 0.345
Brier Clef: 0.2178  (tasa base constante: 0.1998)  LogLoss: 0.6305  AUC: 0.5812
Calibración (¿cuando dice X%, acierta X%?):
              n  p_media  acierto_real
bin                                   
[0.0, 0.2)  112    0.157         0.232
[0.2, 0.3)   87    0.244         0.195
[0.3, 0.4)   41    0.347         0.317
[0.4, 0.5)   32    0.442         0.281
[0.5, 0.6)   39    0.556         0.462
[0.6, 0.7)   38    0.655         0.368
[0.7, 0.8)   17    0.738         0.235

=== SIMULACIÓN (una posición a la vez, costes y funding incluidos) ===
[caso pesimista para velas ambiguas]
 umbral  n  media_R  suma_R   win    pf  max_dd_R   IC90_mediaR  p_perm
   0.25 34    0.103   3.489 0.441 1.178     5.303 [-0.15, 0.38]   0.130
   0.30 35   -0.035  -1.228 0.400 0.946     5.457 [-0.25, 0.34]   0.280
   0.35 36   -0.040  -1.454 0.389 0.939     6.832 [-0.26, 0.28]   0.295
   0.40 35   -0.122  -4.270 0.314 0.823     8.805 [-0.39, 0.25]   0.440
   0.45 32   -0.047  -1.509 0.344 0.928     6.886 [-0.35, 0.32]   0.385
   0.50 32   -0.052  -1.675 0.344 0.922     7.315 [-0.33, 0.29]   0.415
   0.60 17    0.149   2.535 0.412 1.258     4.845 [-0.39, 0.45]   0.200

Referencias sin Clef (todas las velas, sin filtro, solapadas; solo para contexto):
  siempre largo: media -0.070 R | siempre corto: media -0.088 R

NOTA: p_perm = fracción de barajados aleatorios con media >= la real. Si es grande, es compatible con suerte.
NOTA: con pocas operaciones los IC son anchos; no concluyas con n < ~100 por umbral.
```

## Dirección a 24 h (`dir`)

```text
=== BTC | modelo clef-flash | PREGUNTA DIRECCIONAL: ¿precio a 24h > entrada? | 2026-12-11 23:00:00 -> 2026-12-27 04:00:00 | 366 velas ===

tasa base (sube): 0.486   P media de Clef: 0.447
Brier Clef: 0.3504  (constante: 0.2498)  LogLoss: 0.9775  AUC: 0.4477
Correlación de rangos P(sube) vs retorno a 24h (en ATR): -0.0469  (±0.102 ~95% si fuera azar)
Calibración (¿cuando dice X%, sube X%?):
               n  p_media  acierto_real
bin                                    
[0.0, 0.3)   152    0.150         0.467
[0.3, 0.4)    28    0.348         0.571
[0.4, 0.45)    6    0.427         0.833
[0.45, 0.5)    7    0.468         0.857
[0.5, 0.55)   12    0.523         0.667
[0.55, 0.6)   12    0.579         0.750
[0.6, 0.7)    43    0.651         0.488
[0.7, 1.0)   106    0.792         0.396

--- Operar el signo (largo si P>0,5, corto si P<0,5), en unidades de ATR ---
Coste ida y vuelta medio ≈ 0.123 ATR (supuesto 0.11% del nominal)
 |P-0.5|>=   n  aciertos  media_bruta_ATR  media_neta_ATR       IC90_neta
      0.00 366     0.478            0.090          -0.033 [-0.312, 0.246]
      0.03 356     0.478            0.060          -0.062 [-0.345, 0.221]
      0.05 347     0.478            0.073          -0.050 [-0.338, 0.238]
      0.10 329     0.474            0.066          -0.057 [-0.354, 0.241]
      0.15 292     0.466            0.009          -0.112 [-0.433, 0.208]
      0.20 258     0.477            0.030          -0.092 [-0.443, 0.260]

NOTA: muestra aleatoria y dispersa, así que cada fila es casi independiente; el IC es aproximado.
NOTA: un edge real debería tener AUC claramente > 0,5, correlación fuera de ±(1,96/√n) y media neta > 0 con IC por encima de 0.
```

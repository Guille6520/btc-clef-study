# Registro en vivo de Clef sobre BTC

Generado automáticamente el 2026-12-14 06:03 UTC por la Lambda del registro en vivo (ver [`live_aws/`](../live_aws/README.md)). Modelo **clef-flash**; mismo estado, mismas preguntas y mismas versiones que el backtest, guardado con `source = live`. Cada hora se pregunta por la última vela cerrada; nada de esto pudo estar en los datos de entrenamiento de Clef.

| Conjunto | Llamadas en vivo | Con resultado conocido | Primera vela | Última vela |
|---|---:|---:|---|---|
| `tpsl` | 55 | 30 | 2026-12-11 23:00:00 | 2026-12-14 05:00:00 |
| `dir` | 55 | 30 | 2026-12-11 23:00:00 | 2026-12-14 05:00:00 |

> El resultado de cada llamada se conoce 25 horas después. Con pocos cientos de llamadas las métricas son sobre todo ruido: no hay que sacar conclusiones hasta que los intervalos se estrechen.

## TP antes que SL (`tpsl`)

```text
=== BTC | modelo clef-flash | SL 1.5 ATR, TP 3.0 ATR, 24h | 2026-12-11 23:00:00 -> 2026-12-13 04:00:00 | 30 velas ===
Coste ida y vuelta supuesto: 0.1100% del nominal + funding real

--- LONG ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.300   P media de Clef: 0.399
Brier Clef: 0.2577  (tasa base constante: 0.2100)  LogLoss: 0.7097  AUC: 0.2751
Calibración (¿cuando dice X%, acierta X%?):
             n  p_media  acierto_real
bin                                  
[0.0, 0.2)   1    0.173         0.000
[0.2, 0.3)   3    0.251         0.667
[0.3, 0.4)  10    0.346         0.400
[0.4, 0.5)  11    0.448         0.273
[0.5, 0.6)   5    0.532         0.000

--- SHORT ---  ambiguas sin resolver: 0
tasa base (TP antes que SL): 0.000   P media de Clef: 0.215
Brier Clef: 0.0488  (tasa base constante: 0.0000)  LogLoss: 0.2443  AUC: nan
Calibración (¿cuando dice X%, acierta X%?):
             n  p_media  acierto_real
bin                                  
[0.0, 0.2)  13    0.177           0.0
[0.2, 0.3)  15    0.228           0.0
[0.3, 0.4)   2    0.365           0.0

=== SIMULACIÓN (una posición a la vez, costes y funding incluidos) ===
[caso pesimista para velas ambiguas]
 umbral  n  media_R  suma_R   win    pf  max_dd_R IC90_mediaR  p_perm
   0.25  3   -0.488  -1.465 0.333 0.333     1.465  [nan, nan]   0.975
   0.30  2   -0.305  -0.610 0.500 0.453     1.114  [nan, nan]   0.845
   0.35  2   -0.203  -0.405 0.500 0.637     1.118  [nan, nan]   0.875
   0.40  2   -0.205  -0.409 0.500 0.635     1.122  [nan, nan]   0.860
   0.45  2   -0.206  -0.411 0.500 0.634     1.124  [nan, nan]   0.865
   0.50  1    0.713   0.713 1.000   inf     0.000  [nan, nan]   0.500
   0.60  0      NaN   0.000   NaN   NaN     0.000  [nan, nan]     NaN

Referencias sin Clef (todas las velas, sin filtro, solapadas; solo para contexto):
  siempre largo: media +0.399 R | siempre corto: media -1.100 R

NOTA: p_perm = fracción de barajados aleatorios con media >= la real. Si es grande, es compatible con suerte.
NOTA: con pocas operaciones los IC son anchos; no concluyas con n < ~100 por umbral.
```

## Dirección a 24 h (`dir`)

```text
=== BTC | modelo clef-flash | PREGUNTA DIRECCIONAL: ¿precio a 24h > entrada? | 2026-12-11 23:00:00 -> 2026-12-13 04:00:00 | 30 velas ===

tasa base (sube): 0.600   P media de Clef: 0.634
Brier Clef: 0.2714  (constante: 0.2400)  LogLoss: 0.7382  AUC: 0.4537
Correlación de rangos P(sube) vs retorno a 24h (en ATR): -0.0763  (±0.358 ~95% si fuera azar)
Calibración (¿cuando dice X%, sube X%?):
              n  p_media  acierto_real
bin                                   
[0.3, 0.4)    2    0.327         1.000
[0.45, 0.5)   1    0.463         1.000
[0.5, 0.55)   3    0.535         0.667
[0.55, 0.6)   2    0.588         0.500
[0.6, 0.7)   12    0.650         0.500
[0.7, 1.0)   10    0.732         0.600

--- Operar el signo (largo si P>0,5, corto si P<0,5), en unidades de ATR ---
Coste ida y vuelta medio ≈ 0.151 ATR (supuesto 0.11% del nominal)
 |P-0.5|>=  n  aciertos  media_bruta_ATR  media_neta_ATR       IC90_neta
      0.00 30     0.500            0.060          -0.090 [-0.504, 0.324]
      0.03 29     0.517            0.065          -0.085 [-0.513, 0.343]
      0.05 26     0.500            0.008          -0.143 [-0.601, 0.314]
      0.10 24     0.500           -0.007          -0.158 [-0.653, 0.337]

NOTA: muestra aleatoria y dispersa, así que cada fila es casi independiente; el IC es aproximado.
NOTA: un edge real debería tener AUC claramente > 0,5, correlación fuera de ±(1,96/√n) y media neta > 0 con IC por encima de 0.
```

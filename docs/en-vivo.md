# Registro en vivo de Clef sobre BTC

**El registro en vivo empezó el 12-12-2026.**

La infraestructura está en [`live_aws/`](../live_aws/README.md) (una Lambda en AWS que pregunta a
clef-flash cada hora por la última vela cerrada, con las mismas preguntas que el backtest), ya desplegada. Un flujo de GitHub Actions sustituirá este archivo cada lunes por el informe
generado a partir de las llamadas en vivo.

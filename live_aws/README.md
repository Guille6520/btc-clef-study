# Registro en vivo en AWS

Una Lambda pregunta a Clef cada hora por la última vela cerrada de BTC y guarda la respuesta. Es la única
validación sin fuga posible: esas velas no pueden estar en los datos con los que se entrenó el modelo. El
informe se publica cada semana en [`docs/en-vivo.md`](../docs/en-vivo.md).

> **Estado:** preparado y probado offline, **todavía sin desplegar**. Mientras no se configure la cuenta de
> AWS, los flujos de despliegue y del informe se saltan sin fallar.

## Qué hace

```
EventBridge cron(3 * * * ? *)        (minuto 3 de cada hora UTC)
        │
        ▼
Lambda btc-clef-live  (imagen de contenedor, python 3.12, concurrencia reservada 1)
  1. SSM Parameter Store ──► credenciales de Cloudflare (SecureString, solo en memoria)
  2. S3  live.duckdb ──► /tmp     (si no hay velas: arranca con 60 días de historia)
  3. Binance (ccxt) ──► velas 1h y funding nuevos
  4. Workers AI, clef-flash ──► 2 llamadas: tpsl (long/short, SL 1,5 / TP 3) y dir (¿sube a 24 h?)
  5. etiquetado (y velas de 1m para empates) ──► tabla labels
  6. /tmp ──► S3:  live.duckdb, reports/en-vivo.json (cada hora),
                   reports/en-vivo.md (una vez al día, 06 UTC), backups/live-AAAA-Wnn.duckdb (semanal)
        │
        ├─ errores, 3 h sin ejecutarse o cuota agotada ──► CloudWatch Alarm ──► SNS ──► correo
        ▼
GitHub Actions live-report (lunes 07:00 UTC) ──► docs/en-vivo.md en main, si ha cambiado
```

Las llamadas usan **exactamente** el estado, las preguntas, `state_version` y `qset_version` del backtest, y se
guardan con `source = live` en la misma tabla `clef_calls`; el informe es `evaluate.report` filtrado a
`source = live`. Una invocación repetida en la misma hora no vuelve a pagar: lo ya guardado está en caché.

Decisiones:

- **Imagen de contenedor y no zip.** Las dependencias (pandas, numpy, duckdb, ccxt y scikit-learn con scipy,
  que usa la línea base del informe) ocupan ~390 MB descomprimidas (medido con las ruedas manylinux de
  Python 3.12); el límite del zip es 250 MB. Sin scikit-learn serían ~242 MB, demasiado justo.
- **1769 MB y 900 s.** Las invocaciones normales duran segundos, pero el informe diario incluye la simulación
  con permutaciones y crece con el registro (~1 min en un portátil con un año de datos). Por eso se rehace una
  vez al día y la base se sube a S3 antes de generarlo.
- **60 días de arranque.** El régimen de volatilidad usa 500 h, la EMA200 converge y el etiquetado necesita
  H + 600 velas. Con 60 días, la diferencia de la EMA con la del histórico completo es despreciable.
- **Cuota agotada** de Workers AI (código 4006): no es un fallo, se registra `QUOTA_EXCEEDED`, se sube lo que
  haya y salta una alarma propia. Cualquier otro error sube la base y el resumen y después hace fallar la
  invocación (alarma y un reintento de Lambda).
- **Binance bloquea EE. UU.** Por eso la región por defecto es eu-south-2 (España). Un HTTP 451/403 se
  convierte en un error que lo explica.

## Coste estimado

| Servicio | Uso | Coste |
|---|---|---|
| Lambda | ~720 invocaciones/mes, ~15-30 s a 1,7 GB + informe diario ≈ 20-40 mil GB-s | dentro de la capa gratuita permanente (400 mil GB-s) |
| S3 | base de decenas de MB + ~2 días de versiones + copias semanales | céntimos (5 GB gratis el primer año) |
| ECR | 3 imágenes de ~200 MB comprimidas | ~0,05 USD/mes (500 MB gratis el primer año) |
| SSM, KMS, CloudWatch, SNS | 2 parámetros estándar, 3 alarmas, logs 30 días, algún correo | 0 (capa gratuita) |
| Workers AI | 48 llamadas/día × ~2,5 neuronas ≈ 120 de las 10.000 neuronas diarias gratuitas | 0 |

En total, previsiblemente **menos de 0,20 USD al mes**. El presupuesto de 5 USD (`infra/budget.yaml`) avisa por
correo al 80 % del gasto real y al 100 % del previsto. Ojo: la cuota de Workers AI es **por cuenta**; un
backtest grande el mismo día puede agotarla y dejar horas sin registrar (lo avisa la alarma de cuota).

## Puesta en marcha (una sola vez)

**a) Cloudflare:** nada nuevo. Se usan el mismo ID de cuenta y el mismo token de Workers AI que en local.

**b) AWS: activar la región y crear el arranque.**

1. eu-south-2 (España) es una región *opt-in*: en la consola, menú de la cuenta (arriba a la derecha) >
   **Account** > sección **AWS Regions** > *Europe (Spain) eu-south-2* > **Enable**. Tarda unos minutos.
2. Cambia la consola a **Europe (Spain)**. **CloudFormation > Create stack > With new resources** > *Upload a
   template file* > `infra/bootstrap-oidc.yaml`. Nombre de la pila: `btc-clef-bootstrap`. Deja los parámetros
   por defecto (pon `CreateOidcProvider = false` solo si la cuenta ya tiene el proveedor de GitHub). Marca
   *I acknowledge that AWS CloudFormation might create IAM resources with custom names* y crea la pila.
3. En la pestaña **Outputs**, copia `RoleArn`.
4. Presupuesto: cambia la consola a **US East (N. Virginia)** y sube del mismo modo `infra/budget.yaml`
   (pila `btc-clef-budget`, con tu correo). `AWS::Budgets::Budget` no existe en eu-south-2; el presupuesto es
   global y cuenta todas las regiones. Alternativa: *Billing > Budgets > Create budget > Monthly cost budget*.

**c) Credenciales de Cloudflare en SSM** (en **Europe (Spain)**): **Systems Manager > Parameter Store >
Create parameter**, dos veces:

| Name | Tier | Type | Value |
|---|---|---|---|
| `/btc-clef/cloudflare-account-id` | Standard | SecureString (clave `alias/aws/ssm`) | el ID de cuenta de Cloudflare |
| `/btc-clef/cloudflare-api-token` | Standard | SecureString (clave `alias/aws/ssm`) | el token de Workers AI |

**d) GitHub** (*Settings > Secrets and variables > Actions*):

- Variables: `AWS_ROLE_ARN` = el `RoleArn` del paso b; `AWS_REGION` = `eu-south-2` (opcional, es el valor por
  defecto).
- Secreto: `ALERT_EMAIL` = el correo para las alarmas.
- Después del primer despliegue: variable `LIVE_BUCKET` = la salida `BucketName` de la pila `btc-clef-live`
  (`btc-clef-live-<id de cuenta>-eu-south-2`).

**e) Desplegar:** *Actions > deploy > Run workflow* (o cualquier push a main que toque el código). Pasa los
tests, construye la imagen y la despliega. La primera invocación llega en el minuto 3 de la hora siguiente;
para probar antes: **Lambda > btc-clef-live > Test** con el evento `{"report": true}`.

**f) Confirmar el correo:** AWS SNS envía *AWS Notification - Subscription Confirmation*; pulsa *Confirm
subscription*. Sin eso no llegan las alarmas.

## Operación

- `reports/en-vivo.json` en el bucket resume cada hora: llamadas guardadas, con resultado, última vela, errores
  y si se agotó la cuota.
- Logs: CloudWatch, grupo `/aws/lambda/btc-clef-live` (30 días).
- Pausar: **EventBridge > Rules** > la regla `btc-clef-live-...` > *Disable* (o borrar la pila; el bucket se
  conserva).
- Si el despliegue falla con *UnreservedConcurrentExecution below its minimum value*: las cuentas nuevas
  tienen un límite de 10 ejecuciones concurrentes y no dejan reservar. Pide subir la cuota (*Service Quotas >
  Lambda > Concurrent executions*) o crea la variable de GitHub `RESERVED_CONCURRENCY = 0` y vuelve a
  desplegar; con una invocación por hora no se solapan en la práctica.

## Tests

`tests/test_live_aws.py` ejecuta el handler completo sin red ni AWS (dobles de S3, SSM, Binance y Clef):
arranque con historia reciente, segunda invocación en la misma hora sin llamadas nuevas, los dos conjuntos
guardados con `source = live`, informe con llamadas ya etiquetadas, cuota agotada que sube igualmente, secretos
leídos de SSM que no aparecen en logs ni en S3, y el mensaje de bloqueo geográfico.

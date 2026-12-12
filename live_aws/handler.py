"""Registro en vivo de Clef en AWS Lambda: una invocación por hora (EventBridge, minuto 3).

Flujo de cada invocación:
  1. Lee las credenciales de Cloudflare de SSM Parameter Store (SecureString) y las pone en el entorno.
  2. Baja live.duckdb de S3. Si no hay velas, arranca con solo BOOTSTRAP_DAYS días de historia
     (suficiente para las features: régimen de volatilidad de 500 h y EMA200, y para el etiquetado: H + 600 velas).
  3. Descarga velas y funding nuevos de Binance (un 451/403 se explica como bloqueo por región).
  4. Pregunta a Clef (clef-flash) por la última vela cerrada con los DOS conjuntos del backtest, tpsl y dir,
     con el mismo estado, las mismas preguntas y las mismas versiones (source = 'live'). La caché de clef_calls
     hace que una invocación repetida en la misma hora no vuelva a pagar.
  5. Etiqueta resultados y sube la base, un resumen JSON y (una vez al día, o si falta) el informe Markdown.
     El informe es lo caro: tras un año de registro, la simulación con permutaciones de tpsl tarda ~1 min en
     un portátil, por eso se rehace una vez al día (REPORT_HOUR_UTC) y no cada hora.

Idempotente: S3 es la fuente de verdad y la copia local se descarta en cada invocación. Pensado para
concurrencia reservada 1. Una cuota agotada de Workers AI no es un fallo (se registra y se guarda lo que haya);
cualquier otro error se sube en el resumen y después se relanza para que salte la alarma.
"""
import copy
import json
import logging
import os
import re
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import duckdb

from clefbt import clef, config, data, db, evaluate, labeling

log = logging.getLogger("clef_live")
log.setLevel(logging.INFO)
if not logging.getLogger().handlers:              # en local; en Lambda el runtime ya pone su handler
    logging.basicConfig(format="%(levelname)s %(message)s")

SYMBOL = "BTC"
QSETS = ("tpsl", "dir")
QSET_TITLES = {"tpsl": "TP antes que SL (`tpsl`)", "dir": "Dirección a 24 h (`dir`)"}


class GeoBlocked(RuntimeError):
    """Binance rechaza la petición por la ubicación de la región de AWS."""


def settings():
    env = os.environ.get
    return {
        "bucket": os.environ["LIVE_BUCKET"],
        "db_key": env("DB_KEY", "live.duckdb"),
        "report_key": env("REPORT_KEY", "reports/en-vivo.md"),
        "summary_key": env("SUMMARY_KEY", "reports/en-vivo.json"),
        "backup_prefix": env("BACKUP_PREFIX", "backups/"),
        "ssm_account_id": env("SSM_ACCOUNT_ID_PARAM", "/btc-clef/cloudflare-account-id"),
        "ssm_api_token": env("SSM_API_TOKEN_PARAM", "/btc-clef/cloudflare-api-token"),
        "model": env("LIVE_MODEL", "clef-flash"),
        "bootstrap_days": int(env("BOOTSTRAP_DAYS", "60")),
        "report_hour": int(env("REPORT_HOUR_UTC", "6")),
        "work_dir": Path(env("WORK_DIR", str(Path(tempfile.gettempdir()) / "clef-live"))),
    }


# ---------- secretos ----------
def load_secrets(ssm, s):
    """Lee las dos SecureString de SSM y las deja en el entorno para clefbt.clef. Nunca se registran sus valores."""
    for env_name, param in (("CLOUDFLARE_ACCOUNT_ID", s["ssm_account_id"]),
                            ("CLOUDFLARE_API_TOKEN", s["ssm_api_token"])):
        value = (ssm.get_parameter(Name=param, WithDecryption=True)["Parameter"]["Value"] or "").strip()
        if not value:
            raise RuntimeError(f"El parámetro SSM {param} está vacío.")
        os.environ[env_name] = value
    log.info("Credenciales de Cloudflare leídas de SSM (%s, %s).", s["ssm_account_id"], s["ssm_api_token"])


# ---------- S3 ----------
def _is_missing(err):
    code = str(getattr(err, "response", {}).get("Error", {}).get("Code", ""))
    return code in ("404", "NoSuchKey", "NotFound")


def s3_download(s3, bucket, key, path):
    try:
        s3.download_file(bucket, key, str(path))
        return True
    except Exception as e:
        if _is_missing(e):
            return False
        raise


def s3_exists(s3, bucket, key):
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception as e:
        if _is_missing(e):
            return False
        raise


def s3_put_text(s3, bucket, key, text, content_type):
    s3.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType=content_type)


# ---------- Binance ----------
def _geo_code(err):
    msg = str(err)
    m = re.search(r"\b(451|403)\b", msg)
    if m:
        return m.group(1)
    if "restricted location" in msg.lower():
        return "451"
    return None


def binance(fn, *args, **kw):
    """Llama a una función que usa ccxt y convierte un bloqueo geográfico en un error claro."""
    try:
        return fn(*args, **kw)
    except ccxt.BaseError as e:
        code = _geo_code(e)
        if code:
            raise GeoBlocked(
                f"Binance ha rechazado la petición por ubicación (HTTP {code}). La Lambda debe correr en una región "
                f"que Binance no bloquee (por ejemplo eu-north-1); las regiones de EE. UU. están bloqueadas. "
                f"Cambia AWS_REGION y vuelve a desplegar. Detalle: {str(e)[:200]}") from e
        raise


# ---------- pasos ----------
def qset_cfg(cfg, qs, model):
    c = copy.deepcopy(cfg)
    c["clef"]["question_set"] = qs
    c["clef"]["model"] = model
    return c


def _err(summary, step, e):
    msg = clef.redact(f"{step}: {type(e).__name__}: {e}")
    summary["errors"].append(msg)
    log.error("ERROR en %s: %s", step, msg)


def update_market(con, cfg, s, now):
    n = con.execute("SELECT count(*) FROM candles_1h WHERE symbol=?", [SYMBOL]).fetchall()[0][0]
    start = None
    if n == 0:
        start = (now - timedelta(days=s["bootstrap_days"])).strftime("%Y-%m-%d")
        log.info("Base sin velas: arranque con historia desde %s (%d días).", start, s["bootstrap_days"])
    binance(data.download_candles_1h, con, cfg, SYMBOL, start=start)
    binance(data.download_funding, con, cfg, SYMBOL, start=start)
    return start


def counts(con, c, model):
    """Llamadas en vivo de un conjunto y cuántas tienen ya resultado conocido."""
    sv, qv = c["clef"]["state_version"], clef.qset_version(c)
    H = int(c["labeling"]["horizon_hours"])
    base = ("FROM clef_calls k WHERE k.symbol=? AND k.model=? AND k.state_version=? AND k.qset_version=? "
            "AND k.source='live'")
    args = [SYMBOL, model, sv, qv]
    n, first, last = con.execute(f"SELECT count(*), min(ts), max(ts) {base}", args).fetchall()[0]
    if clef.question_set(c) == "dir":
        max_ts = con.execute("SELECT max(ts) FROM candles_1h WHERE symbol=?", [SYMBOL]).fetchall()[0][0]
        labeled = 0 if max_ts is None else con.execute(
            f"SELECT count(*) {base} AND k.ts <= ?", args + [max_ts - timedelta(hours=H + 1)]).fetchall()[0][0]
    else:
        lab = c["labeling"]
        labeled = con.execute(
            f"SELECT count(*) {base} AND EXISTS (SELECT 1 FROM labels l WHERE l.symbol=k.symbol AND l.ts=k.ts "
            "AND l.direction='long' AND l.sl_atr=? AND l.tp_atr=? AND l.horizon_h=?)",
            args + [lab["main_sl_atr"], lab["main_tp_atr"], H]).fetchall()[0][0]
    return {"calls_live": int(n), "labeled": int(labeled),
            "first_ts": None if first is None else str(first), "last_ts": None if last is None else str(last)}


def build_report(con, cfg, model, now, summary):
    lines = [
        "# Registro en vivo de Clef sobre BTC",
        "",
        f"Generado automáticamente el {now:%Y-%m-%d %H:%M} UTC por la Lambda del registro en vivo "
        f"(ver [`live_aws/`](../live_aws/README.md)). Modelo **{model}**; mismo estado, mismas preguntas y mismas "
        "versiones que el backtest, guardado con `source = live`. Cada hora se pregunta por la última vela cerrada; "
        "nada de esto pudo estar en los datos de entrenamiento de Clef.",
        "",
        "| Conjunto | Llamadas en vivo | Con resultado conocido | Primera vela | Última vela |",
        "|---|---:|---:|---|---|",
    ]
    for qs in QSETS:
        k = summary["qsets"].get(qs) or counts(con, qset_cfg(cfg, qs, model), model)
        lines.append(f"| `{qs}` | {k['calls_live']} | {k['labeled']} | {k['first_ts'] or '-'} | {k['last_ts'] or '-'} |")
    lines += ["", "> El resultado de cada llamada se conoce 25 horas después. Con pocos cientos de llamadas las "
              "métricas son sobre todo ruido: no hay que sacar conclusiones hasta que los intervalos se estrechen.", ""]
    for qs in QSETS:
        c = qset_cfg(cfg, qs, model)
        k = summary["qsets"].get(qs) or counts(con, c, model)
        lines += [f"## {QSET_TITLES[qs]}", ""]
        if k["labeled"] == 0:
            lines += ["Todavía no hay llamadas en vivo con resultado conocido.", ""]
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                txt = evaluate.report_text(con, c, SYMBOL, model=model, source="live")
            lines += ["```text", txt.rstrip(), "```", ""]
        except (Exception, SystemExit) as e:
            lines += [f"No se pudo evaluar todavía: {clef.redact(e)}", ""]
    return "\n".join(lines)


# ---------- invocación ----------
def run_once(s3, ssm, event=None, now=None, cfg=None):
    t0 = time.monotonic()
    event = event or {}
    s = settings()
    now = now or datetime.now(timezone.utc)
    bucket = s["bucket"]
    summary = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "symbol": SYMBOL, "model": s["model"],
               "bootstrap_start": None, "last_candle_ts": None, "qsets": {}, "quota_exceeded": False,
               "report_regenerated": False, "errors": []}

    s["work_dir"].mkdir(parents=True, exist_ok=True)
    db_path = s["work_dir"] / "live.duckdb"
    for p in (db_path, Path(str(db_path) + ".wal")):    # un contenedor caliente puede tener una copia vieja
        p.unlink(missing_ok=True)

    load_secrets(ssm, s)
    cfg = cfg or config.load()
    existed = s3_download(s3, bucket, s["db_key"], db_path)
    log.info("Base %s: %s.", s["db_key"], "descargada de S3" if existed else "no existe, se crea")
    con = duckdb.connect(str(db_path))
    con.execute(db.SCHEMA)

    market_ok = False
    try:
        summary["bootstrap_start"] = update_market(con, cfg, s, now)
        market_ok = True
    except (Exception, SystemExit) as e:
        _err(summary, "descarga de mercado", e)
    last = con.execute("SELECT max(ts) FROM candles_1h WHERE symbol=?", [SYMBOL]).fetchall()[0][0]
    summary["last_candle_ts"] = None if last is None else str(last)

    if market_ok:
        for qs in QSETS:
            c = qset_cfg(cfg, qs, s["model"])
            try:
                res = clef.live(c, con, SYMBOL, download=False) or {}
            except (Exception, SystemExit) as e:
                _err(summary, f"Clef {qs}", e)
                continue
            summary["qsets"][qs] = {"saved_now": res.get("saved", 0), "clef_errors": res.get("errors", 0)}
            if res.get("quota"):
                summary["quota_exceeded"] = True
                log.warning("QUOTA_EXCEEDED: cuota diaria de Workers AI agotada en %s: %s", qs, clef.redact(res["quota"]))
            elif res.get("errors"):
                _err(summary, f"Clef {qs}", RuntimeError(f"{res['errors']} llamadas fallidas"))
        try:
            binance(labeling.run_labeling, con, cfg, SYMBOL)
        except (Exception, SystemExit) as e:
            _err(summary, "etiquetado", e)

    for qs in QSETS:
        summary["qsets"].setdefault(qs, {}).update(counts(con, qset_cfg(cfg, qs, s["model"]), s["model"]))

    con.execute("CHECKPOINT")
    con.close()
    # la base se sube ANTES del informe: si el informe tarda demasiado, las llamadas ya pagadas no se pierden
    s3.upload_file(str(db_path), bucket, s["db_key"])

    if event.get("report") or now.hour == s["report_hour"] or not s3_exists(s3, bucket, s["report_key"]):
        report = None
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            report = build_report(con, cfg, s["model"], now, summary)
        except Exception as e:
            _err(summary, "informe", e)
        finally:
            con.close()
        if report is not None:
            s3_put_text(s3, bucket, s["report_key"], report, "text/markdown; charset=utf-8")
            summary["report_regenerated"] = True
        iso = now.isocalendar()
        backup_key = f"{s['backup_prefix']}live-{iso[0]}-W{iso[1]:02d}.duckdb"
        if not s3_exists(s3, bucket, backup_key):     # copia semanal que no caduca con el versionado
            s3.upload_file(str(db_path), bucket, backup_key)
            log.info("Copia semanal guardada en %s.", backup_key)
    summary["duration_s"] = round(time.monotonic() - t0, 1)
    s3_put_text(s3, bucket, s["summary_key"], json.dumps(summary, indent=1, ensure_ascii=False),
                "application/json")
    log.info("RESUMEN %s", json.dumps(summary, ensure_ascii=False))
    if summary["errors"]:
        raise RuntimeError("Invocación con errores (la base y el resumen se han subido): "
                           + " | ".join(summary["errors"]))
    return summary


def handler(event, context):
    import boto3                                  # incluido en la imagen; los tests usan dobles sin boto3

    os.environ.setdefault("HOME", tempfile.gettempdir())   # en Lambda solo /tmp es escribible
    return run_once(boto3.client("s3"), boto3.client("ssm"), event=event if isinstance(event, dict) else {})

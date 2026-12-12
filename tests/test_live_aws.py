"""Lambda del registro en vivo, sin red ni AWS: S3, SSM, Binance (ccxt) y Clef sustituidos por dobles."""
import json
import logging
import tomllib
from datetime import datetime

import ccxt
import duckdb
import numpy as np
import pandas as pd
import pytest
import requests

from clefbt import clef, config, data
from live_aws import handler

ACCOUNT, TOKEN = "acct0123456789abcdef", "tok-SECRETO-no-debe-salir"
BUCKET = "bucket-de-prueba"
HOUR_MS = 3_600_000
# "ahora" fijo de los dobles de Binance: así dos invocaciones seguidas ven exactamente las mismas velas
FAKE_NOW_MS = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp() * 1000)


# ---------- dobles ----------
class FakeClientError(Exception):
    def __init__(self, code):
        super().__init__(f"An error occurred ({code})")
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self):
        self.objects = {}

    def download_file(self, bucket, key, filename):
        if (bucket, key) not in self.objects:
            raise FakeClientError("404")
        with open(filename, "wb") as f:
            f.write(self.objects[(bucket, key)])

    def upload_file(self, filename, bucket, key):
        with open(filename, "rb") as f:
            self.objects[(bucket, key)] = f.read()

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[(Bucket, Key)] = Body

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FakeClientError("404")
        return {}

    def text(self, key):
        return self.objects[(BUCKET, key)].decode("utf-8")


class FakeSSM:
    def __init__(self):
        self.calls = []

    def get_parameter(self, Name, WithDecryption=False):
        self.calls.append((Name, WithDecryption))
        values = {"/btc-clef/cloudflare-account-id": ACCOUNT, "/btc-clef/cloudflare-api-token": TOKEN}
        return {"Parameter": {"Name": Name, "Value": values[Name]}}


def _price(ms):
    t = ms / HOUR_MS
    return 50_000 + 2_000 * np.sin(t / 37.0) + 800 * np.sin(t / 5.3) + 300 * np.cos(t * 1.7)


class FakeBinance:
    """Velas deterministas hasta FAKE_NOW_MS (1h y 1m) y funding cada 8 h."""
    blocked = False

    def __init__(self, *a, **kw):
        pass

    def fetch_ohlcv(self, pair, tf, since=None, limit=1000):
        if self.blocked:
            raise ccxt.ExchangeNotAvailable(
                'binance GET https://api.binance.com/api/v3/klines 451 {"code":0,"msg":"Service unavailable from a '
                'restricted location according to b. Eligibility in https://www.binance.com/en/terms."}')
        step = HOUR_MS if tf == "1h" else 60_000
        t = -(-since // step) * step
        rows = []
        while t + step <= FAKE_NOW_MS and len(rows) < limit:
            o, c = _price(t), _price(t + step)
            rows.append([t, o, max(o, c) * 1.002, min(o, c) * 0.998, c, 10.0 + (t // step) % 7])
            t += step
        return rows

    def fetch_funding_rate_history(self, pair, since=None, limit=1000):
        step = 8 * HOUR_MS
        t = -(-since // step) * step
        rows = []
        while t <= FAKE_NOW_MS and len(rows) < limit:
            rows.append({"timestamp": t, "fundingRate": 0.0001 * np.sin(t / step)})
            t += step
        return rows


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        return self._body


@pytest.fixture
def env(monkeypatch, tmp_path):
    for var in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "REPORT_HOUR_UTC"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LIVE_BUCKET", BUCKET)
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("REPORT_HOUR_UTC", "99")          # el informe solo se genera si falta o se pide
    monkeypatch.setattr(data.ccxt, "binance", FakeBinance)
    monkeypatch.setattr(data.ccxt, "binanceusdm", FakeBinance)
    monkeypatch.setattr(FakeBinance, "blocked", False)
    monkeypatch.setattr(clef.time, "sleep", lambda s: None)
    with open(config.ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)                            # sin config.load(): no se toca ningún .env local
    return cfg


@pytest.fixture
def clef_ok(monkeypatch):
    posts = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posts.append(json)
        assert headers["Authorization"] == f"Bearer {TOKEN}" and ACCOUNT in url
        answers = {k: {"type": "noul", "noul": 0.3 + 0.01 * i} for i, k in enumerate(json["questions"])}
        return FakeResponse(200, {"success": True, "result": {"answers": answers}})

    monkeypatch.setattr(clef.requests, "post", fake_post)
    return posts


def _db(s3, tmp_path):
    p = tmp_path / "copia.duckdb"
    p.write_bytes(s3.objects[(BUCKET, "live.duckdb")])
    return duckdb.connect(str(p))


def _calls(s3, tmp_path):
    con = _db(s3, tmp_path)
    try:
        return con.execute("SELECT ts, model, qset_version, source FROM clef_calls ORDER BY qset_version").df()
    finally:
        con.close()


# ---------- tests ----------
def test_bootstrap_downloads_only_recent_history_and_asks_both_question_sets(env, clef_ok, tmp_path):
    s3, ssm = FakeS3(), FakeSSM()
    summary = handler.run_once(s3, ssm, cfg=env)

    assert summary["bootstrap_start"] is not None and summary["errors"] == []
    con = _db(s3, tmp_path)
    n, first = con.execute("SELECT count(*), min(ts) FROM candles_1h").fetchone()
    nf = con.execute("SELECT count(*) FROM funding").fetchone()[0]
    nl = con.execute("SELECT count(*) FROM labels").fetchone()[0]
    con.close()
    assert 59 * 24 <= n <= 61 * 24                       # 60 días, no desde 2017
    assert first >= datetime(2020, 1, 1) and nf > 0 and nl > 0

    calls = _calls(s3, tmp_path)
    assert len(clef_ok) == 2                              # una llamada por conjunto
    assert set(calls["qset_version"]) == {clef.qset_version(handler.qset_cfg(env, q, "clef-flash"))
                                          for q in ("tpsl", "dir")} == {"q1-main-h24-sl1.5-tp3.0", "dir1-h24"}
    assert set(calls["source"]) == {"live"} and set(calls["model"]) == {"clef-flash"}
    assert calls["ts"].nunique() == 1 and str(calls["ts"].iloc[0]) == summary["last_candle_ts"]

    # dos llamadas de la dir (1 pregunta) y de tpsl (2 preguntas), con las mismas preguntas que el backtest
    assert sorted(len(p["questions"]) for p in clef_ok) == [1, 2]
    assert all(p["model"] == "clef-flash" for p in clef_ok)

    report = s3.text("reports/en-vivo.md")
    assert "Registro en vivo" in report and "Todavía no hay llamadas en vivo con resultado" in report
    js = json.loads(s3.text("reports/en-vivo.json"))
    assert js["qsets"]["tpsl"]["calls_live"] == 1 and js["qsets"]["dir"]["calls_live"] == 1
    assert ssm.calls == [("/btc-clef/cloudflare-account-id", True), ("/btc-clef/cloudflare-api-token", True)]
    assert any(k[1].startswith("backups/live-") for k in s3.objects)


def test_second_invocation_in_the_same_hour_does_not_pay_twice(env, clef_ok, tmp_path):
    s3, ssm = FakeS3(), FakeSSM()
    handler.run_once(s3, ssm, cfg=env)
    assert len(clef_ok) == 2
    summary = handler.run_once(s3, ssm, cfg=env)
    assert len(clef_ok) == 2                              # sin llamadas nuevas
    assert summary["bootstrap_start"] is None
    assert all(summary["qsets"][q]["saved_now"] == 0 for q in ("tpsl", "dir"))
    assert len(_calls(s3, tmp_path)) == 2


def test_report_evaluates_live_calls_once_they_have_outcomes(env, clef_ok, tmp_path):
    s3, ssm = FakeS3(), FakeSSM()
    handler.run_once(s3, ssm, cfg=env)
    # simula 10 días de registro en vivo anteriores (probabilidades sintéticas) y devuelve la base a S3
    p = tmp_path / "work2.duckdb"
    p.write_bytes(s3.objects[(BUCKET, "live.duckdb")])
    con = duckdb.connect(str(p))
    ts = con.execute("SELECT ts FROM candles_1h ORDER BY ts").df()["ts"].iloc[-300:-60]
    rng = np.random.default_rng(1)
    rows = []
    for t in ts:
        for qs in ("tpsl", "dir"):
            c = handler.qset_cfg(env, qs, "clef-flash")
            keys = list(clef.build_questions(c))
            rows.append(("BTC", t, "clef-flash", "v1", clef.qset_version(c), "live", "{}",
                         json.dumps({k: float(rng.uniform(0.1, 0.7)) for k in keys}), "{}"))
    clef._flush(con, rows)
    con.close()
    s3.objects[(BUCKET, "live.duckdb")] = p.read_bytes()

    summary = handler.run_once(s3, ssm, event={"report": True}, cfg=env)
    assert summary["report_regenerated"] and summary["qsets"]["tpsl"]["labeled"] == len(ts)
    report = s3.text("reports/en-vivo.md")
    assert "TP antes que SL" in report and "Brier Clef" in report and "PREGUNTA DIRECCIONAL" in report
    assert "No se pudo evaluar" not in report


def test_quota_exhausted_is_not_a_failure_and_everything_is_still_uploaded(env, monkeypatch, tmp_path, caplog):
    body = {"errors": [{"code": 4006, "message": "you have used up your daily free allocation of 10,000 neurons"}],
            "success": False}
    monkeypatch.setattr(clef.requests, "post", lambda *a, **k: FakeResponse(429, body))
    s3 = FakeS3()
    with caplog.at_level(logging.INFO, logger="clef_live"):
        summary = handler.run_once(s3, FakeSSM(), cfg=env)
    assert summary["quota_exceeded"] is True and summary["errors"] == []
    assert {(BUCKET, "live.duckdb"), (BUCKET, "reports/en-vivo.json"), (BUCKET, "reports/en-vivo.md")} <= set(s3.objects)
    assert json.loads(s3.text("reports/en-vivo.json"))["quota_exceeded"] is True
    assert "QUOTA_EXCEEDED" in caplog.text                # lo cuenta el filtro de métricas de CloudWatch
    assert len(_calls(s3, tmp_path)) == 0


def test_secrets_come_from_ssm_and_never_reach_logs_or_s3(env, monkeypatch, tmp_path, caplog, capsys):
    def failing_post(url, headers=None, json=None, timeout=None):
        raise requests.ConnectionError(f"HTTPSConnectionPool(host='api.cloudflare.com'): Max retries exceeded "
                                       f"with url: {url} (auth {headers['Authorization']})")

    monkeypatch.setattr(clef.requests, "post", failing_post)
    s3 = FakeS3()
    with caplog.at_level(logging.INFO, logger="clef_live"), pytest.raises(RuntimeError, match="llamadas fallidas") as exc:
        handler.run_once(s3, FakeSSM(), cfg=env)
    out = capsys.readouterr()
    everything = caplog.text + out.out + out.err + str(exc.value) + "".join(
        v.decode("utf-8", "ignore") for k, v in s3.objects.items() if not k[1].endswith(".duckdb"))
    assert "Credenciales de Cloudflare" in caplog.text
    assert TOKEN not in everything and ACCOUNT not in everything
    assert (BUCKET, "reports/en-vivo.json") in s3.objects   # el resumen se sube aunque la invocación falle


def test_geo_block_gives_a_clear_error_and_does_not_call_clef(env, clef_ok, monkeypatch):
    monkeypatch.setattr(FakeBinance, "blocked", True)
    s3 = FakeS3()
    with pytest.raises(RuntimeError) as exc:
        handler.run_once(s3, FakeSSM(), cfg=env)
    msg = str(exc.value)
    assert "HTTP 451" in msg and "eu-north-1" in msg and "GeoBlocked" in msg
    assert clef_ok == []
    js = json.loads(s3.text("reports/en-vivo.json"))
    assert js["errors"] and "ubicación" in js["errors"][0]


def test_bootstrap_start_does_not_change_backtest_downloads(monkeypatch):
    seen = []

    class Spy(FakeBinance):
        def fetch_ohlcv(self, pair, tf, since=None, limit=1000):
            seen.append(since)
            return []

    monkeypatch.setattr(data.ccxt, "binance", Spy)
    con = duckdb.connect()
    from clefbt import db
    con.execute(db.SCHEMA)
    cfg = {"data": {"start": "2017-08-17", "ccxt": {"BTC": {"spot": "BTC/USDT"}}}}
    data.download_candles_1h(con, cfg, "BTC")
    data.download_candles_1h(con, cfg, "BTC", start="2026-01-01")
    assert seen == [data._ms("2017-08-17"), data._ms("2026-01-01")]


def test_redact_hides_cloudflare_credentials(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", TOKEN)
    assert clef.redact(f"url /accounts/{ACCOUNT}/ai Bearer {TOKEN}") == "url /accounts/***/ai Bearer ***"


def test_s3_errors_other_than_missing_are_not_swallowed():
    class Denied(FakeS3):
        def download_file(self, bucket, key, filename):
            raise FakeClientError("403")

    with pytest.raises(FakeClientError):
        handler.s3_download(Denied(), BUCKET, "live.duckdb", "x")
    assert handler.s3_download(FakeS3(), BUCKET, "live.duckdb", "x") is False


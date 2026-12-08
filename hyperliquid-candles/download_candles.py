#!/usr/bin/env python3
"""Scarica le candele (OHLCV) dall'API pubblica di Hyperliquid e le salva in CSV.

Usa solo l'endpoint pubblico `POST https://api.hyperliquid.xyz/info`
(`type: candleSnapshot`): nessuna chiave, nessun account, nessuna dipendenza
esterna (solo libreria standard di Python 3.9+).

Esempi:
    python3 download_candles.py                       # BTC, 5m, ultimi 7 giorni
    python3 download_candles.py --days 17             # tutto lo storico disponibile
    python3 download_candles.py --start 2026-12-01 --end 2026-12-05
    python3 download_candles.py --coin ETH --interval 15m -o data/ETH_15m.csv

Se il CSV di destinazione esiste gia', le nuove candele vengono unite a quelle
presenti (chiave: orario di apertura), cosi' eseguendo lo script periodicamente
si accumula uno storico piu' lungo di quello che l'API conserva.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

API_URL = "https://api.hyperliquid.xyz/info"

# L'API restituisce al massimo 5000 candele per richiesta e conserva solo
# le ~5000 candele piu' recenti per ogni intervallo.
MAX_CANDLES_PER_REQUEST = 5000

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

CSV_FIELDS = [
    "open_time_ms",
    "open_time_utc",
    "close_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trades",
]

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def post_info(payload: dict, timeout: float = 30.0, max_retries: int = 5):
    """POST all'endpoint /info con retry esponenziale sugli errori temporanei."""
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries):
        request = urllib.request.Request(
            API_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS or attempt == max_retries - 1:
                detail = exc.read().decode("utf-8", "replace")[:300]
                hint = (
                    " (l'API risponde 500 anche quando l'asset non esiste: "
                    "controlla --coin)"
                    if exc.code == 500
                    else ""
                )
                raise RuntimeError(
                    f"HTTP {exc.code} da Hyperliquid: {detail}{hint}"
                ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Errore di rete verso {API_URL}: {exc}") from exc
        time.sleep(2**attempt)
    raise RuntimeError("Numero massimo di tentativi superato")  # pragma: no cover


def fetch_candles(coin: str, interval: str, start_ms: int, end_ms: int) -> list[dict]:
    """Scarica tutte le candele tra start_ms ed end_ms, paginando le richieste."""
    step = INTERVAL_MS[interval]
    by_open_time: dict[int, dict] = {}
    cursor = start_ms

    while cursor < end_ms:
        batch = post_info(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                },
            }
        )
        if not isinstance(batch, list):
            raise RuntimeError(f"Risposta inattesa dall'API: {str(batch)[:300]}")
        if not batch:
            break

        for candle in batch:
            by_open_time[int(candle["t"])] = candle

        last_open = max(int(c["t"]) for c in batch)
        print(
            f"  ricevute {len(batch):>4} candele fino a {format_utc(last_open)}",
            file=sys.stderr,
        )
        if len(batch) < MAX_CANDLES_PER_REQUEST:
            break
        cursor = last_open + step

    # L'API include anche la candela che apre esattamente a end_ms: la escludiamo
    # cosi' il periodo e' [start, end) e intervalli adiacenti non si sovrappongono.
    return [by_open_time[t] for t in sorted(by_open_time) if start_ms <= t < end_ms]


def format_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def candle_to_row(candle: dict) -> dict:
    """Converte una candela dell'API in una riga del CSV.

    Prezzi e volume restano le stringhe originali dell'API, per non perdere
    precisione con conversioni a float.
    """
    open_ms = int(candle["t"])
    return {
        "open_time_ms": open_ms,
        "open_time_utc": format_utc(open_ms),
        "close_time_ms": int(candle["T"]),
        "open": candle["o"],
        "high": candle["h"],
        "low": candle["l"],
        "close": candle["c"],
        "volume": candle["v"],
        "trades": candle["n"],
    }


def read_existing(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_FIELDS:
            raise RuntimeError(
                f"{path} esiste ma ha colonne diverse da quelle attese; "
                "usa un altro file con --output oppure --overwrite."
            )
        return {int(row["open_time_ms"]): row for row in reader}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Scrive il CSV in modo atomico (file temporaneo + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def parse_datetime(value: str) -> int:
    """Converte una data ISO 8601 (UTC se senza fuso orario) in millisecondi."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"data non valida: {value!r} (usa es. 2026-12-01 o 2026-12-01T14:30)"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scarica candele da Hyperliquid (API pubblica) in un file CSV."
    )
    parser.add_argument("--coin", default="BTC", help="asset (default: BTC)")
    parser.add_argument(
        "--interval",
        default="5m",
        choices=list(INTERVAL_MS),
        help="intervallo delle candele (default: 5m)",
    )
    parser.add_argument(
        "--days",
        type=float,
        default=7.0,
        help="giorni di storico da scaricare se --start non e' indicato (default: 7)",
    )
    parser.add_argument(
        "--start", type=parse_datetime, help="inizio, ISO 8601 UTC (es. 2026-12-01)"
    )
    parser.add_argument(
        "--end", type=parse_datetime, help="fine, ISO 8601 UTC (default: adesso)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="CSV di destinazione (default: data/<COIN>_<INTERVALLO>.csv)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="sovrascrive il CSV invece di unire le candele a quelle gia' presenti",
    )
    parser.add_argument(
        "--include-open",
        action="store_true",
        help="include anche la candela ancora in formazione (default: esclusa)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    now_ms = int(time.time() * 1000)
    end_ms = args.end if args.end is not None else now_ms
    start_ms = (
        args.start
        if args.start is not None
        else end_ms - int(timedelta(days=args.days).total_seconds() * 1000)
    )
    if start_ms >= end_ms:
        print("Errore: l'inizio deve precedere la fine.", file=sys.stderr)
        return 2

    output = args.output or Path("data") / f"{args.coin}_{args.interval}.csv"

    print(
        f"Scarico {args.coin} {args.interval} da {format_utc(start_ms)} "
        f"a {format_utc(end_ms)}...",
        file=sys.stderr,
    )
    try:
        candles = fetch_candles(args.coin, args.interval, start_ms, end_ms)
        if not args.include_open:
            candles = [c for c in candles if int(c["T"]) < now_ms]
        if not candles:
            print(
                "Nessuna candela restituita: controlla il nome dell'asset e il periodo "
                "(l'API conserva solo le ~5000 candele piu' recenti).",
                file=sys.stderr,
            )
            return 1

        rows = {} if args.overwrite else read_existing(output)
        already_present = len(rows)
        for candle in candles:
            row = candle_to_row(candle)
            rows[row["open_time_ms"]] = row
        ordered = [rows[t] for t in sorted(rows)]
        write_csv(output, ordered)
    except RuntimeError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 1

    first_ms = int(candles[0]["t"])
    if first_ms - start_ms > INTERVAL_MS[args.interval]:
        print(
            f"Nota: la prima candela disponibile e' del {format_utc(first_ms)}; "
            "l'API non conserva dati piu' vecchi per questo intervallo.",
            file=sys.stderr,
        )
    print(
        f"Salvate {len(ordered)} candele in {output} "
        f"({len(ordered) - already_present} nuove, {len(candles)} scaricate; "
        f"dal {ordered[0]['open_time_utc']} al {ordered[-1]['open_time_utc']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

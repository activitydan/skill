# hyperliquid-candles

Scarica le candele OHLCV di Hyperliquid (default: **BTC a 5 minuti**) e le salva in un CSV.

- Solo dati pubblici: usa l'endpoint `POST https://api.hyperliquid.xyz/info` (`candleSnapshot`), senza chiavi né account.
- Nessuna dipendenza: basta Python 3.9+ (solo libreria standard).

## Uso

```bash
python3 download_candles.py
```

Scarica gli ultimi 7 giorni di BTC a 5 minuti in `data/BTC_5m.csv`.

| Opzione | Default | Descrizione |
|---|---|---|
| `--coin` | `BTC` | Asset (es. `ETH`, `SOL`) |
| `--interval` | `5m` | `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, `8h`, `12h`, `1d` |
| `--days` | `7` | Giorni di storico, se `--start` non è indicato |
| `--start` / `--end` | — / adesso | Periodo in ISO 8601 UTC (es. `2026-12-01` o `2026-12-01T14:30`) |
| `-o`, `--output` | `data/<COIN>_<INTERVALLO>.csv` | File di destinazione |
| `--overwrite` | no | Sovrascrive il CSV invece di unire le candele |
| `--include-open` | no | Include la candela ancora in formazione |

Esempi:

```bash
python3 download_candles.py --days 17
```

```bash
python3 download_candles.py --start 2026-12-01 --end 2026-12-05 -o data/btc_dicembre.csv
```

## Formato del CSV

| Colonna | Significato |
|---|---|
| `open_time_ms` | Apertura della candela, epoch in millisecondi (UTC) |
| `open_time_utc` | Apertura in ISO 8601 (es. `2026-12-01T00:05:00Z`) |
| `close_time_ms` | Chiusura della candela, epoch in millisecondi |
| `open`, `high`, `low`, `close` | Prezzi in USD |
| `volume` | Volume scambiato, in unità dell'asset (BTC) |
| `trades` | Numero di scambi nella candela |

Prezzi e volume sono scritti esattamente come li restituisce l'API (nessun arrotondamento).

## Limiti dello storico

Hyperliquid conserva solo le **~5000 candele più recenti** per ogni intervallo: a 5 minuti sono circa 17 giorni. Chiedendo un periodo più lungo, lo script salva ciò che è disponibile e avvisa da quale data partono i dati.

Per costruire uno storico più lungo, basta rieseguire lo script periodicamente: se il CSV esiste già, le nuove candele vengono **unite** a quelle presenti (senza duplicati, chiave `open_time_ms`). Ad esempio con cron, una volta al giorno:

```bash
0 6 * * * cd /percorso/hyperliquid-candles && python3 download_candles.py --days 2
```

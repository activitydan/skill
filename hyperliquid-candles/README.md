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

## Regimi di mercato con HMM (`hmm_regimes.py`)

Addestra con [hmmlearn](https://hmmlearn.readthedocs.io/) un Hidden Markov Model gaussiano a 4 stati sulle candele scaricate e calcola, per ogni candela, la probabilità di ogni stato.

```bash
pip install -r requirements.txt
```

```bash
python3 hmm_regimes.py
```

Legge `data/BTC_5m.csv` e produce `data/BTC_5m_regimes.csv` (una riga per candela) e `data/BTC_5m_regimes.png` (prezzo, stato più probabile e probabilità dei quattro stati). A video stampa le medie di ogni stato, la matrice di transizione e le ultime candele.

**Feature** (calcolate solo su dati passati, finestra `--window`, default 48 candele = 4 ore):

- `ret`: rendimento logaritmico cumulato sulla finestra;
- `vol`: deviazione standard dei rendimenti a 1 candela nella finestra (il modello ne usa il logaritmo).

Con i rendimenti a singola candela l'HMM distingue solo livelli di volatilità (le medie dei rendimenti sono tutte ≈ 0), quindi i trend non emergono: per questo il rendimento è misurato su più candele.

**Nomi degli stati**, assegnati dopo l'addestramento in base alle medie stimate:

| Stato | Regola |
|---|---|
| `trend_su` | rendimento medio più alto |
| `trend_giu` | rendimento medio più basso |
| `squeeze` | dei due restanti, volatilità media più bassa |
| `laterale` | l'altro: rendimento ≈ 0, volatilità intermedia |

**Colonne del CSV**: `open_time_ms`, `open_time_utc`, `close`, `ret`, `vol`, `stato` (il più probabile), `p_trend_su`, `p_trend_giu`, `p_laterale`, `p_squeeze` (sommano a 1).

| Opzione | Default | Descrizione |
|---|---|---|
| `-i`, `--input` | `data/BTC_5m.csv` | CSV delle candele |
| `--window` | `48` | Candele della finestra di rendimento e volatilità |
| `--causal` | no | Probabilità che usano solo i dati fino a ogni candela |
| `--init` | `regimi` | `regimi` (deterministico) o `casuale` (migliore di `--n-init` partenze) |
| `-o`, `--plot`, `--no-plot`, `--tail` | — | File di uscita e righe stampate |

Da tenere presente:

- **Probabilità smussate vs causali.** Di default le probabilità sono quelle smussate (`predict_proba`, forward-backward): per ogni candela usano anche le candele *successive*, quindi sono adatte a etichettare lo storico ma non sono ciò che avresti visto in tempo reale. Con `--causal` ogni probabilità usa solo i dati fino a quella candela. In entrambi i casi i parametri del modello sono stimati sull'intero campione.
- **Ottimi locali.** La verosimiglianza ha molti ottimi locali e il risultato dipende dal punto di partenza di EM. Con `--init regimi` le medie partono dai quattro regimi attesi e l'esito è riproducibile; con `--init casuale` si sceglie la soluzione più verosimile tra più partenze casuali, che di solito separa gli stati soprattutto per livello di volatilità, con trend meno netti.
- **È una descrizione, non una previsione.** Gli stati riassumono ciò che rendimento e volatilità hanno fatto nelle ultime `--window` candele; non dicono dove andrà il prezzo.

## Limiti dello storico

Hyperliquid conserva solo le **~5000 candele più recenti** per ogni intervallo: a 5 minuti sono circa 17 giorni. Chiedendo un periodo più lungo, lo script salva ciò che è disponibile e avvisa da quale data partono i dati.

Per costruire uno storico più lungo, basta rieseguire lo script periodicamente: se il CSV esiste già, le nuove candele vengono **unite** a quelle presenti (senza duplicati, chiave `open_time_ms`). Ad esempio con cron, una volta al giorno:

```bash
0 6 * * * cd /percorso/hyperliquid-candles && python3 download_candles.py --days 2
```

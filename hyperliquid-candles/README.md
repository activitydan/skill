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
| `--source` | `hyperliquid` | `hyperliquid` oppure `coinbase` (storico lungo, vedi sotto) |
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

## Regole operative (`strategy.py`)

Applica le regole ai regimi dell'HMM, candela per candela, e le simula sullo storico. **Non invia ordini** e non usa chiavi: è un simulatore sui dati pubblici.

```bash
python3 strategy.py
```

Produce `data/BTC_5m_signals.csv` (decisione e valore del conto per ogni candela), `data/BTC_5m_trades.csv` (operazioni, eseguite e solo simulate) e `data/BTC_5m_equity.png` (prezzo, curva del capitale e drawdown). A video stampa i risultati per strategia, il riepilogo del backtest e l'indicazione sull'ultima candela.

Per un backtest su un periodo lungo, ad esempio sei mesi:

```bash
python3 download_candles.py --source coinbase --days 190
```

```bash
python3 strategy.py -i data/BTC_5m_coinbase.csv
```

Su sei mesi di candele a 5 minuti la stima ripetuta dell'HMM richiede qualche minuto.

**Filtro.** Si usa la probabilità *causale* dello stato più probabile. Sotto `--threshold` (default 0,80) non si fa niente: nessun nuovo ingresso; un'eventuale posizione aperta resta con il suo stop e il suo obiettivo.

**Strategia per stato** (segnale alla chiusura della candela, ingresso all'apertura successiva):

| Stato | Ingresso | Stop loss | Obiettivo |
|---|---|---|---|
| `trend_su` | Long sul ritracciamento: nelle ultime 3 candele il prezzo ha toccato l'EMA 20 e la candela chiude sopra l'EMA, in rialzo | Sotto il minimo delle ultime 5 candele, meno 0,25 ATR | 2 volte il rischio |
| `trend_giu` | Short sul rimbalzo (speculare) | Sopra il massimo delle ultime 5 candele, più 0,25 ATR | 2 volte il rischio |
| `laterale` | Long se la chiusura è nel quinto inferiore del range delle 48 candele precedenti; short se è nel quinto superiore | 0,5 ATR oltre il bordo del range | Il quinto opposto del range |
| `squeeze` | Solo sulla rottura: long se la chiusura supera il massimo del range, short se scende sotto il minimo | 1 ATR dentro il range | 2 volte il rischio |

Una sola posizione reale alla volta. Si esce su stop, obiettivo, oppure se compare con probabilità ≥ soglia il trend contrario alla posizione. Se stop e obiettivo cadono nella stessa candela si assume lo stop. Le operazioni con obiettivo più vicino dello stop vengono scartate. Commissioni: 4,5 punti base per lato (`--fee-bps`).

**Dimensione: Half-Kelly con tetto al 5%.** Per ogni strategia, sulle sue operazioni già chiuse: `f* = p − (1 − p) / b`, con `p` = quota di operazioni in guadagno e `b` = guadagno medio / perdita media (in multipli del rischio, al netto delle commissioni). La frazione usata è `f = min(0,5 · f*, 5%)`.

- Finché una strategia ha meno di 10 operazioni chiuse (`--kelly-min-trades`), o se il suo Kelly è ≤ 0, la dimensione è **zero**: l'operazione viene solo simulata, fino alla sua chiusura, per aggiornare le statistiche. Le operazioni simulate non bloccano quelle reali.
- `--cap-mode posizione` (default): `f` è il controvalore della posizione in rapporto al conto. Mai più del 5% investito, nessuna leva; la perdita allo stop è `f ×` distanza dello stop.
- `--cap-mode rischio`: `f` è la perdita allo stop in rapporto al conto. Il controvalore diventa `f /` distanza dello stop: con stop a 0,3–1% dal prezzo significa posizioni di più volte il conto (leva).

**Niente dati futuri.** L'HMM è stimato sulle prime `--warmup` candele (default 1440 = 5 giorni) e ristimato ogni `--refit-every` candele (default 288 = 1 giorno) solo sui dati già passati; indicatori e probabilità usano solo candele chiuse. Le regole partono dopo il periodo di warmup. Se una ristima non ha più uno stato nettamente rialzista e uno nettamente ribassista (rendimenti medi tutti vicini a zero, stati distinti solo dalla volatilità), viene scartata e resta in uso la precedente.

**Riepilogo del backtest**, commissioni incluse:

- *Operazioni eseguite*: quelle con dimensione > 0; su queste si calcolano percentuale di vincenti, R medio e profit factor.
- *Segnali saltati*, per motivo: stato sotto la soglia di probabilità (contati una volta per episodio), Half-Kelly non ancora stimabile, Half-Kelly ≤ 0, un'altra posizione già aperta, obiettivo più vicino dello stop.
- *Drawdown massimo*: massima discesa del conto dal suo massimo precedente, con le posizioni aperte valutate a ogni chiusura di candela.
- *Confronto a dimensione fissa*: le stesse regole senza Half-Kelly, con ogni segnale eseguito sempre alla dimensione massima (5%). Serve a vedere cosa fanno le strategie quando Half-Kelly tiene il conto fermo; nel grafico è la seconda curva.

I parametri delle regole (EMA, ATR, ampiezze, rapporto rischio/rendimento) sono valori di partenza ragionevoli nella classe `Params`, non ottimizzati: con pochi giorni di storico qualsiasi ottimizzazione sarebbe adattamento ai dati.

## Limiti dello storico

Hyperliquid conserva solo le **~5000 candele più recenti** per ogni intervallo: a 5 minuti sono circa 17 giorni. Chiedendo un periodo più lungo, lo script salva ciò che è disponibile e avvisa da quale data partono i dati.

Per uno storico più lungo c'è `--source coinbase`: scarica le candele spot `<COIN>-USD` dall'API pubblica di Coinbase Exchange (senza chiavi), nello stesso formato, in `data/<COIN>_<INTERVALLO>_coinbase.csv`. Non sono i prezzi del perpetual di Hyperliquid ma quelli di un altro mercato dello stesso asset: sul periodo comune i rendimenti a 5 minuti delle due serie hanno correlazione 0,998 e i prezzi differiscono in media di circa 10 punti base. La colonna `trades` resta vuota (Coinbase non la pubblica).

Per costruire uno storico più lungo, basta rieseguire lo script periodicamente: se il CSV esiste già, le nuove candele vengono **unite** a quelle presenti (senza duplicati, chiave `open_time_ms`). Ad esempio con cron, una volta al giorno:

```bash
0 6 * * * cd /percorso/hyperliquid-candles && python3 download_candles.py --days 2
```

#!/usr/bin/env python3
"""Regole operative sui regimi dell'HMM, con backtest e dimensionamento Half-Kelly.

Per ogni candela chiusa:

1. si calcola la probabilita' causale di ogni stato (solo dati fino a quella
   candela) con l'HMM di `hmm_regimes.py`;
2. se lo stato piu' probabile e' sotto la soglia (default 0.80) non si fa niente;
3. altrimenti si applica la strategia dello stato:

   trend_su   long sui ritracciamenti (ritorno alla media mobile, poi ripartenza)
   trend_giu  short sui rimbalzi (speculare)
   laterale   compra vicino al minimo del range, vendi vicino al massimo
   squeeze    entra solo sulla rottura del range, nella direzione della rottura

Ogni operazione ha sempre uno stop loss. La dimensione e' Half-Kelly, stimato
sulle operazioni gia' chiuse della stessa strategia, con un tetto (default 5%
del conto).

Non invia ordini: e' un simulatore su dati storici pubblici, non usa chiavi.

Esempi:
    python3 strategy.py
    python3 strategy.py --refit-every 96        # HMM ristimato ogni 8 ore
    python3 strategy.py --cap-mode rischio      # Half-Kelly e 5% sulla perdita allo stop
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from hmm_regimes import STATE_LABELS, STATE_NAMES, RegimeModel, build_features


@dataclass
class Params:
    threshold: float = 0.80     # probabilita' minima dello stato per operare
    range_window: int = 48      # candele che definiscono il range (laterale, squeeze)
    range_zone: float = 0.20    # "vicino" a minimo/massimo = quinto esterno del range
    ema_period: int = 20        # media mobile per i ritracciamenti nei trend
    pullback_lookback: int = 3  # il ritracciamento deve essere avvenuto in queste candele
    swing_lookback: int = 5     # candele per minimo/massimo recente (stop nei trend)
    atr_period: int = 14
    stop_buffer_atr: float = 0.25   # margine dello stop oltre il minimo/massimo recente
    range_stop_atr: float = 0.50    # stop oltre il bordo del range (laterale)
    breakout_stop_atr: float = 1.00  # stop rientrando nel range (squeeze)
    reward_risk: float = 2.0    # obiettivo in multipli del rischio (trend, squeeze)
    min_reward_risk: float = 1.0  # sotto questo rapporto l'operazione si scarta
    fee_bps: float = 4.5        # commissione per lato, in punti base del controvalore
    kelly_fraction: float = 0.5  # Half-Kelly
    kelly_min_trades: int = 10  # operazioni chiuse necessarie per stimare Kelly
    max_fraction: float = 0.05  # tetto: 5% del conto
    cap_mode: str = "posizione"  # a cosa si applicano Half-Kelly e tetto (vedi position_size)
    sizing: str = "kelly"       # "kelly" = Half-Kelly; "fissa" = sempre il tetto (confronto)
    capital: float = 10_000.0


@dataclass
class Signal:
    strategy: str
    side: int            # +1 long, -1 short
    stop: float
    target: float | None  # None = obiettivo a `reward_risk` volte il rischio


def add_indicators(candles: pd.DataFrame, params: Params) -> pd.DataFrame:
    """Indicatori calcolati solo su candele gia' chiuse (nessun dato futuro)."""
    data = candles.copy()
    previous_close = data["close"].shift(1)
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr"] = true_range.rolling(params.atr_period).mean()
    data["ema"] = data["close"].ewm(span=params.ema_period, adjust=False).mean()
    # Range delle candele precedenti, esclusa quella corrente: cosi' una chiusura
    # fuori dal range e' una rottura riconoscibile.
    data["range_high"] = data["high"].rolling(params.range_window).max().shift(1)
    data["range_low"] = data["low"].rolling(params.range_window).min().shift(1)
    return data


def signal_at(i: int, state: str, data: dict[str, np.ndarray], params: Params) -> Signal | None:
    """Segnale di ingresso alla chiusura della candela `i` per lo stato dato."""
    close, open_, atr = data["close"][i], data["open"][i], data["atr"][i]
    range_high, range_low = data["range_high"][i], data["range_low"][i]
    if not np.isfinite([atr, range_high, range_low]).all() or atr <= 0:
        return None

    if state in ("trend_su", "trend_giu"):
        if i + 1 < max(params.pullback_lookback, params.swing_lookback):
            return None
        recent = slice(i - params.pullback_lookback + 1, i + 1)
        swing = slice(i - params.swing_lookback + 1, i + 1)
        ema = data["ema"]
        if state == "trend_su":
            # Ritracciamento: i prezzi sono scesi fino alla media e la candela
            # chiude di nuovo sopra, in rialzo.
            pulled_back = (data["low"][recent] <= ema[recent]).any()
            if pulled_back and close > ema[i] and close > open_:
                stop = data["low"][swing].min() - params.stop_buffer_atr * atr
                return Signal(state, +1, stop, None)
        else:
            # Rimbalzo: i prezzi sono saliti fino alla media e la candela chiude
            # di nuovo sotto, in ribasso.
            bounced = (data["high"][recent] >= ema[recent]).any()
            if bounced and close < ema[i] and close < open_:
                stop = data["high"][swing].max() + params.stop_buffer_atr * atr
                return Signal(state, -1, stop, None)
        return None

    width = range_high - range_low
    if width <= 0:
        return None

    if state == "laterale":
        if not range_low <= close <= range_high:
            return None  # fuori dal range: non e' piu' un laterale da comprare/vendere
        position = (close - range_low) / width
        if position <= params.range_zone:
            return Signal(
                state, +1,
                stop=range_low - params.range_stop_atr * atr,
                target=range_low + (1 - params.range_zone) * width,
            )
        if position >= 1 - params.range_zone:
            return Signal(
                state, -1,
                stop=range_high + params.range_stop_atr * atr,
                target=range_low + params.range_zone * width,
            )
        return None

    if state == "squeeze":
        if close > range_high:
            return Signal(state, +1, range_high - params.breakout_stop_atr * atr, None)
        if close < range_low:
            return Signal(state, -1, range_low + params.breakout_stop_atr * atr, None)
    return None


def kelly_estimate(r_multiples: list[float], params: Params) -> dict:
    """Kelly dalle operazioni chiuse: f* = p - (1 - p) / b.

    p = quota di operazioni in guadagno, b = guadagno medio / perdita media
    (in multipli del rischio, al netto delle commissioni). La frazione usata e'
    `kelly_fraction` (0.5 = Half-Kelly) volte f*, mai negativa.
    """
    n = len(r_multiples)
    result = {"n": n, "p": np.nan, "b": np.nan, "kelly": np.nan, "fraction": 0.0}
    if n < params.kelly_min_trades:
        return result
    r = np.asarray(r_multiples)
    wins, losses = r[r > 0], r[r <= 0]
    p = len(wins) / n
    if len(wins) == 0:
        kelly, b = -1.0, 0.0
    elif len(losses) == 0 or losses.mean() == 0:
        kelly, b = p, np.inf
    else:
        b = wins.mean() / -losses.mean()
        kelly = p - (1 - p) / b
    result.update(p=p, b=b, kelly=kelly, fraction=max(0.0, params.kelly_fraction * kelly))
    return result


def position_size(kelly_frac: float, stop_distance: float, params: Params) -> tuple[float, float]:
    """Restituisce (rischio, controvalore) come frazioni del conto.

    `stop_distance` e' la distanza dello stop in frazione del prezzo d'ingresso.
    La frazione f = min(Half-Kelly, tetto) si applica:

    - "posizione": al controvalore della posizione. Mai piu' del 5% del conto
      investito, nessuna leva; la perdita allo stop e' f * distanza dello stop.
    - "rischio": alla perdita allo stop. Il controvalore diventa f / distanza
      dello stop e, con stop vicini, supera il conto di molte volte (leva).
    """
    if kelly_frac <= 0 or stop_distance <= 0:
        return 0.0, 0.0
    fraction = min(kelly_frac, params.max_fraction)
    if params.cap_mode == "rischio":
        return fraction, fraction / stop_distance
    return fraction * stop_distance, fraction


SKIP_REASONS = {
    "sotto_soglia": "stato sotto la soglia di probabilita'",
    "kelly_non_stimabile": "Half-Kelly non ancora stimabile (poche operazioni chiuse)",
    "kelly_non_positivo": "Half-Kelly <= 0",
    "altra_posizione": "un'altra posizione era gia' aperta",
    "rapporto_basso": "obiettivo piu' vicino dello stop",
}


def backtest(data: pd.DataFrame, params: Params) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Applica le regole candela per candela. Ingresso all'apertura successiva.

    Ogni segnale diventa un'operazione seguita fino alla chiusura, anche quando
    la dimensione e' zero: il suo esito serve a stimare Kelly per la strategia.
    Le operazioni "eseguite" sono quelle con dimensione > 0, al massimo una alla
    volta; quelle solo simulate non bloccano le altre (al massimo una aperta per
    strategia). Restituisce decisioni per candela, operazioni e segnali saltati.
    """
    arrays = {c: data[c].to_numpy(dtype=float) for c in
              ("open", "high", "low", "close", "atr", "ema", "range_high", "range_low")}
    probabilities = data[[f"p_{name}" for name in STATE_NAMES]].to_numpy()
    best = probabilities.argmax(axis=1)
    times = data["open_time_utc"].to_numpy()
    fee = params.fee_bps / 10_000
    n = len(data)

    equity = params.capital
    closed_r: dict[str, list[float]] = {name: [] for name in STATE_NAMES}
    trades: list[dict] = []
    rows: list[dict] = []
    skipped = {reason: 0 for reason in SKIP_REASONS}
    open_positions: dict[str, dict] = {}  # al massimo una per strategia
    pending: Signal | None = None
    last_below_threshold = None

    def net_r(position: dict, price: float) -> tuple[float, float]:
        """Risultato lordo e netto, in multipli del rischio, uscendo a `price`."""
        side, entry, risk = position["side"], position["entry"], position["risk_per_unit"]
        gross = side * (price - entry) / risk
        return gross, gross - fee * (entry + price) / risk

    def close_position(position: dict, i: int, price: float, reason: str) -> None:
        nonlocal equity
        r_gross, r_net = net_r(position, price)
        pnl = position["risk_fraction"] * position["equity_at_entry"] * r_net
        equity += pnl
        if reason != "fine dati":
            closed_r[position["strategy"]].append(r_net)
        trades.append(
            {
                "strategia": position["strategy"],
                "lato": "long" if position["side"] > 0 else "short",
                "eseguita": position["risk_fraction"] > 0,
                "motivo_non_eseguita": position["skip"],
                "entrata_utc": position["entry_time"],
                "prezzo_entrata": position["entry"],
                "stop": position["stop"],
                "target": position["target"],
                "uscita_utc": times[i],
                "prezzo_uscita": price,
                "motivo_uscita": reason,
                "r_lordo": r_gross,
                "r_netto": r_net,
                "kelly": position["kelly"],
                "rischio_%_conto": position["risk_fraction"] * 100,
                "posizione_%_conto": position["notional_fraction"] * 100,
                "pnl": pnl,
                "conto_dopo": equity,
            }
        )
        del open_positions[position["strategy"]]

    for i in range(n):
        open_, high, low, close = (arrays[k][i] for k in ("open", "high", "low", "close"))

        # 1) Eventuale ingresso deciso alla chiusura precedente.
        if pending is not None and pending.strategy not in open_positions:
            entry, side, stop = open_, pending.side, pending.stop
            risk_per_unit = side * (entry - stop)
            target = pending.target
            if target is None and risk_per_unit > 0:
                target = entry + side * params.reward_risk * risk_per_unit
            reward_per_unit = side * (target - entry) if target is not None else -1.0
            if risk_per_unit <= 0 or reward_per_unit / risk_per_unit < params.min_reward_risk:
                skipped["rapporto_basso"] += 1
            else:
                kelly = kelly_estimate(closed_r[pending.strategy], params)
                fraction = params.max_fraction if params.sizing == "fissa" else kelly["fraction"]
                if params.sizing == "fissa":
                    skip = ""
                elif kelly["n"] < params.kelly_min_trades:
                    skip = "kelly_non_stimabile"
                elif fraction <= 0:
                    skip = "kelly_non_positivo"
                else:
                    skip = ""
                if not skip and any(p["risk_fraction"] > 0 for p in open_positions.values()):
                    skip = "altra_posizione"
                if skip:
                    skipped[skip] += 1
                    risk_fraction = notional_fraction = 0.0
                else:
                    risk_fraction, notional_fraction = position_size(
                        fraction, risk_per_unit / entry, params
                    )
                open_positions[pending.strategy] = {
                    "strategy": pending.strategy, "side": side, "entry": entry,
                    "stop": stop, "target": target, "risk_per_unit": risk_per_unit,
                    "entry_time": times[i], "kelly": kelly["kelly"], "skip": skip,
                    "risk_fraction": risk_fraction, "notional_fraction": notional_fraction,
                    "equity_at_entry": equity,
                }
        pending = None

        # 2) Gestione delle posizioni aperte: prima lo stop (ipotesi prudente se
        #    stop e obiettivo cadono nella stessa candela), poi l'obiettivo.
        state = STATE_NAMES[best[i]]
        confident = probabilities[i, best[i]] >= params.threshold
        for position in list(open_positions.values()):
            side, stop, target = position["side"], position["stop"], position["target"]
            if (side > 0 and low <= stop) or (side < 0 and high >= stop):
                # Se la candela apre gia' oltre lo stop si esce all'apertura (peggio).
                gapped = (side > 0 and open_ < stop) or (side < 0 and open_ > stop)
                close_position(position, i, open_ if gapped else stop, "stop loss")
            elif (side > 0 and high >= target) or (side < 0 and low <= target):
                close_position(position, i, target, "obiettivo")
            elif confident and (
                (side > 0 and state == "trend_giu") or (side < 0 and state == "trend_su")
            ):
                close_position(position, i, close, "trend contrario")

        # 3) Nuovo segnale per la strategia dello stato, se non ha gia' una posizione.
        #    Sotto la soglia di probabilita' non si fa niente: si conta solo il
        #    segnale che la strategia avrebbe dato (una volta per episodio).
        signal = None
        below_threshold = None
        if state not in open_positions:
            candidate = signal_at(i, state, arrays, params)
            if confident:
                signal = candidate
                if i < n - 1:
                    pending = candidate
            elif candidate is not None:
                below_threshold = (state, candidate.side)
                if below_threshold != last_below_threshold:
                    skipped["sotto_soglia"] += 1
        last_below_threshold = below_threshold

        # Conto valutato ai prezzi di chiusura, posizione aperta compresa.
        real = [p for p in open_positions.values() if p["risk_fraction"] > 0]
        unrealized = sum(
            p["risk_fraction"] * p["equity_at_entry"] * net_r(p, close)[1] for p in real
        )
        rows.append(
            {
                "open_time_utc": times[i],
                "close": close,
                "stato": state,
                "p_stato": probabilities[i, best[i]],
                "strategia": state if confident else "nessuna",
                "segnale": "" if signal is None else ("long" if signal.side > 0 else "short"),
                "stop_segnale": np.nan if signal is None else signal.stop,
                "posizione": "flat" if not real else ("long" if real[0]["side"] > 0 else "short"),
                "conto": equity + unrealized,
            }
        )

    for position in list(open_positions.values()):
        close_position(position, n - 1, arrays["close"][-1], "fine dati")

    return pd.DataFrame(rows), pd.DataFrame(trades), skipped


def walk_forward_probabilities(
    features: pd.DataFrame, warmup: int, refit_every: int, seed: int
) -> tuple[pd.DataFrame, RegimeModel, dict]:
    """Probabilita' causali senza guardare avanti, ne' nei dati ne' nei parametri.

    L'HMM viene stimato sulle prime `warmup` candele e poi ristimato ogni
    `refit_every` candele su tutto lo storico disponibile in quel momento. Ogni
    blocco di candele riceve le probabilita' del modello stimato prima di esso.
    Se una ristima non ha stati di trend riconoscibili (vedi
    `RegimeModel.has_trend_states`) viene scartata e resta in uso la precedente.
    """
    blocks, start, model = [], warmup, None
    counts = {"stime": 0, "scartate": 0}
    total = -(-(len(features) - warmup) // refit_every)
    while start < len(features):
        end = min(start + refit_every, len(features))
        candidate = RegimeModel(features.iloc[:start], "regimi", 1, seed)
        counts["stime"] += 1
        if model is None or candidate.has_trend_states():
            model = candidate
        else:
            counts["scartate"] += 1
        blocks.append(model.probabilities(features.iloc[:end], causal=True).iloc[start:end])
        start = end
        if total > 20 and counts["stime"] % 20 == 0:
            print(f"  HMM: {counts['stime']}/{total} stime", file=sys.stderr)
    return pd.concat(blocks), model, counts


def strategy_table(trades: pd.DataFrame, params: Params) -> pd.DataFrame:
    rows = []
    for name in STATE_NAMES:
        subset = trades[(trades["strategia"] == name) & (trades["motivo_uscita"] != "fine dati")]
        executed = subset[subset["eseguita"]]
        kelly = kelly_estimate(subset["r_netto"].tolist(), params)
        rows.append(
            {
                "strategia": name,
                "segnali": len(subset),
                "vincenti_%": (subset["r_netto"] > 0).mean() * 100 if len(subset) else np.nan,
                "R_lordo": subset["r_lordo"].mean() if len(subset) else np.nan,
                "R_netto": subset["r_netto"].mean() if len(subset) else np.nan,
                "payoff_b": kelly["b"],
                "kelly_%": kelly["kelly"] * 100,
                "half_kelly_%": kelly["fraction"] * 100,
                "eseguite": len(executed),
                "pnl": executed["pnl"].sum(),
            }
        )
    return pd.DataFrame(rows).set_index("strategia")


def performance(per_candle: pd.DataFrame, trades: pd.DataFrame, params: Params) -> dict:
    """Numeri di sintesi del backtest sulle operazioni eseguite (dimensione > 0)."""
    executed = trades[trades["eseguita"]] if len(trades) else trades
    equity = per_candle["conto"]
    drawdown = equity / equity.cummax() - 1
    trough = int(drawdown.idxmin())
    peak = int(equity.iloc[: trough + 1].idxmax())
    wins = executed[executed["pnl"] > 0]["pnl"].sum() if len(executed) else 0.0
    losses = -executed[executed["pnl"] < 0]["pnl"].sum() if len(executed) else 0.0
    return {
        "trades": len(executed),
        "win_rate": (executed["r_netto"] > 0).mean() if len(executed) else np.nan,
        "avg_r": executed["r_netto"].mean() if len(executed) else np.nan,
        "profit_factor": wins / losses if losses > 0 else np.nan,
        "final": equity.iloc[-1],
        "return": equity.iloc[-1] / params.capital - 1,
        "max_drawdown": drawdown.min(),
        "drawdown_from": per_candle["open_time_utc"].iloc[peak],
        "drawdown_to": per_candle["open_time_utc"].iloc[trough],
        "max_position": executed["posizione_%_conto"].max() if len(executed) else 0.0,
        "max_risk": executed["rischio_%_conto"].max() if len(executed) else 0.0,
        "drawdown": drawdown,
    }


def plot_equity(per_candle: pd.DataFrame, stats: dict, params: Params, path: Path,
                title: str, reference: pd.DataFrame | None = None,
                reference_stats: dict | None = None) -> None:
    """Prezzo, curva del capitale e drawdown: tre pannelli, un asse ciascuno.

    `reference` e' il conto del confronto a dimensione fissa (tutti i segnali
    eseguiti): stessa unita' e stesso asse della curva principale.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    ink, muted, grid, axis, series = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
    reference_color = "#f47230"
    main_label = "Regole con Half-Kelly"
    reference_label = f"Tutti i segnali a dimensione fissa ({params.max_fraction * 100:g}%)"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.edgecolor": axis,
            "axes.linewidth": 0.8,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )

    def money(value: float, decimals: int = 0) -> str:
        text = f"{value:,.{decimals}f}"
        return text.replace(",", "X").replace(".", ",").replace("X", ".")

    def percent(value: float, decimals: int = 2) -> str:
        return f"{value * 100:+.{decimals}f}%".replace(".", ",")

    times = pd.to_datetime(per_candle["open_time_utc"], utc=True)
    equity = per_candle["conto"]
    drawdown = stats["drawdown"] * 100

    fig, (price_ax, equity_ax, drawdown_ax) = plt.subplots(
        3, 1, figsize=(12, 8.6), sharex=True,
        gridspec_kw={"height_ratios": [1.5, 2.4, 1.2], "hspace": 0.28},
    )

    price_ax.plot(times, per_candle["close"], color=ink, linewidth=0.9)
    price_ax.set_title("Prezzo di chiusura BTC (USD)", loc="left", fontsize=10, color=ink)
    price_ax.yaxis.set_major_formatter(lambda value, _: money(value))

    curves = [(equity, drawdown, stats, series, main_label)]
    if reference is not None:
        curves.insert(0, (reference["conto"], reference_stats["drawdown"] * 100,
                          reference_stats, reference_color, reference_label))
    lowest = min(curve[0].min() for curve in curves)
    highest = max(curve[0].max() for curve in curves)
    deepest = min(curve[1].min() for curve in curves)

    equity_ax.axhline(params.capital, color=axis, linewidth=0.8)
    equity_ax.set_title("Capitale (USD), posizioni aperte valutate a ogni chiusura",
                        loc="left", fontsize=10, color=ink)
    decimals = 0 if highest - lowest > 50 else 2
    equity_ax.yaxis.set_major_formatter(lambda value, _: money(value, decimals))
    worst = " · ".join(
        f"{'Half-Kelly' if label == main_label else 'dimensione fissa'} "
        f"{percent(curve_stats['max_drawdown'])}"
        for _, _, curve_stats, _, label in reversed(curves)
    )
    drawdown_ax.set_title(f"Drawdown dal massimo precedente (%). Massimo: {worst}",
                          loc="left", fontsize=10, color=ink)
    for values, losses, curve_stats, color, label in curves:
        is_main = label == main_label
        equity_ax.plot(times, values, color=color, linewidth=1.6, label=label)
        equity_ax.plot([times.iloc[-1]], [values.iloc[-1]], marker="o", markersize=5,
                       color=color, markeredgecolor="white", markeredgewidth=1.2,
                       clip_on=False)
        # Etichetta di fine linea: la curva che finisce piu' in alto la porta sopra,
        # l'altra sotto, cosi' non si sovrappongono.
        above = values.iloc[-1] >= max(curve[0].iloc[-1] for curve in curves)
        equity_ax.annotate(
            f"{money(values.iloc[-1], 2)} ({percent(curve_stats['return'])})",
            xy=(times.iloc[-1], values.iloc[-1]),
            xytext=(-6, 9 if above else -14), textcoords="offset points",
            ha="right", va="bottom" if above else "top",
            fontsize=9.5, color=ink, fontweight="bold",
        )
        drawdown_ax.plot(times, losses, color=color, linewidth=1.2)
        trough = int(losses.idxmin())
        if curve_stats["max_drawdown"] < 0:  # il punto segna il minimo
            drawdown_ax.plot([times.iloc[trough]], [losses.iloc[trough]], marker="o",
                             markersize=5, color=color, markeredgecolor="white",
                             markeredgewidth=1.2)
    # Margine verticale perche' le etichette di fine linea stiano dentro il riquadro.
    span = max(highest - lowest, 1e-9)
    equity_ax.set_ylim(lowest - 0.16 * span, highest + 0.14 * span)
    if reference is not None:
        handles, labels = equity_ax.get_legend_handles_labels()
        equity_ax.legend(handles[::-1], labels[::-1], loc="lower left", frameon=False,
                         fontsize=9, labelcolor=ink, handlelength=1.6)
    if deepest < 0:
        drawdown_ax.set_ylim(deepest * 1.2, 0)
    drawdown_ax.yaxis.set_major_formatter(
        lambda value, _: f"{value:.2f}%".replace(".", ",") if abs(deepest) < 1
        else f"{value:.0f}%"
    )

    for ax in (price_ax, equity_ax, drawdown_ax):
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    drawdown_ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    drawdown_ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    drawdown_ax.set_xlabel("Data (UTC)", color=muted)
    price_ax.set_xlim(times.iloc[0], times.iloc[-1])

    win_rate = "n.d." if np.isnan(stats["win_rate"]) else f"{stats['win_rate'] * 100:.0f}%"
    subtitle = (
        f"{stats['trades']} operazioni eseguite · {win_rate} vincenti · "
        f"risultato {percent(stats['return'])} · drawdown massimo "
        f"{percent(stats['max_drawdown'])} · commissioni incluse"
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.875, bottom=0.07)
    fig.text(0.08, 0.955, title, fontsize=14, fontweight="bold", color=ink, ha="left")
    fig.text(0.08, 0.925, subtitle, fontsize=9.5, color=muted, ha="left")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    defaults = Params()
    parser = argparse.ArgumentParser(
        description="Regole operative sui regimi HMM, con backtest e Half-Kelly."
    )
    parser.add_argument("-i", "--input", type=Path, default=Path("data/BTC_5m.csv"),
                        help="CSV delle candele (default: data/BTC_5m.csv)")
    parser.add_argument("--window", type=int, default=48,
                        help="finestra delle feature dell'HMM, in candele (default: 48)")
    parser.add_argument("--warmup", type=int, default=1440,
                        help="candele iniziali usate solo per la prima stima dell'HMM "
                        "(default: 1440 = 5 giorni a 5m)")
    parser.add_argument("--refit-every", type=int, default=288,
                        help="ogni quante candele l'HMM viene ristimato su tutti i dati "
                        "disponibili fino a quel momento (default: 288 = 1 giorno a 5m)")
    parser.add_argument("--threshold", type=float, default=defaults.threshold,
                        help="probabilita' minima dello stato per operare (default: 0.80)")
    parser.add_argument("--max-fraction", type=float, default=defaults.max_fraction,
                        help="tetto della dimensione, frazione del conto (default: 0.05)")
    parser.add_argument("--cap-mode", choices=["rischio", "posizione"],
                        default=defaults.cap_mode,
                        help="Half-Kelly e tetto si applicano al controvalore della "
                        "posizione ('posizione', default, senza leva) oppure alla perdita "
                        "allo stop ('rischio', comporta leva)")
    parser.add_argument("--kelly-min-trades", type=int, default=defaults.kelly_min_trades,
                        help="operazioni chiuse necessarie per stimare Kelly (default: 10)")
    parser.add_argument("--reward-risk", type=float, default=defaults.reward_risk,
                        help="obiettivo in multipli del rischio per trend e squeeze (default: 2)")
    parser.add_argument("--fee-bps", type=float, default=defaults.fee_bps,
                        help="commissione per lato in punti base (default: 4.5)")
    parser.add_argument("--capital", type=float, default=defaults.capital,
                        help="conto iniziale simulato (default: 10000)")
    parser.add_argument("--no-plot", action="store_true",
                        help="non genera il grafico della curva del capitale")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    pd.set_option("display.width", 220)

    if not args.input.exists():
        print(f"Errore: {args.input} non esiste. Esegui prima download_candles.py.",
              file=sys.stderr)
        return 1
    if args.warmup < 500 or args.refit_every < 1:
        print("Errore: servono --warmup >= 500 e --refit-every >= 1.", file=sys.stderr)
        return 2

    params = Params(
        threshold=args.threshold, max_fraction=args.max_fraction, cap_mode=args.cap_mode,
        kelly_min_trades=args.kelly_min_trades, reward_risk=args.reward_risk,
        fee_bps=args.fee_bps, capital=args.capital,
    )

    candles = pd.read_csv(args.input).sort_values("open_time_ms").reset_index(drop=True)
    features = build_features(candles, args.window)
    if len(features) <= args.warmup:
        print(f"Errore: servono piu' di {args.warmup} candele utili "
              f"(ce ne sono {len(features)}).", file=sys.stderr)
        return 1

    probabilities, regime_model, fits = walk_forward_probabilities(
        features, args.warmup, args.refit_every, args.seed
    )
    data = add_indicators(candles, params).join(probabilities, how="inner")
    data = data.reset_index(drop=True)

    per_candle, trades, skipped = backtest(data, params)
    stats = performance(per_candle, trades, params)
    # Confronto: stesse regole, ma ogni segnale eseguito sempre alla dimensione massima.
    fixed_candles, fixed_trades, _ = backtest(data, replace(params, sizing="fissa"))
    fixed = performance(fixed_candles, fixed_trades, params)

    stem = args.input.with_suffix("")
    signals_path = stem.with_name(stem.name + "_signals.csv")
    trades_path = stem.with_name(stem.name + "_trades.csv")
    per_candle.to_csv(signals_path, index=False, float_format="%.8g")
    trades.to_csv(trades_path, index=False, float_format="%.8g")

    print(f"HMM stimato sulle prime {args.warmup} candele e ristimato {fits['stime'] - 1} "
          f"volte (ogni {args.refit_every} candele) solo su dati gia' passati;")
    print(f"ristime scartate perche' senza stati di trend riconoscibili: {fits['scartate']}")
    print(f"Regole applicate a {len(data)} candele: {data['open_time_utc'].iloc[0]} -> "
          f"{data['open_time_utc'].iloc[-1]}\n")

    print("Medie degli stati nell'ultima stima usata:")
    states = pd.DataFrame(
        {"rend_%": regime_model.mean_ret * 100, "vol_%": regime_model.mean_vol * 100},
        index=[regime_model.names[k] for k in range(len(STATE_NAMES))],
    ).loc[STATE_NAMES]
    print(states.to_string(float_format=lambda v: f"{v:7.3f}"))

    if not trades.empty:
        print("\nPer strategia, su tutti i segnali seguiti fino alla chiusura (eseguiti o solo\n"
              "simulati). R = risultato medio in multipli del rischio, prima e dopo le\n"
              "commissioni; Kelly e' quello che dimensionerebbe la prossima operazione:")
        print(strategy_table(trades, params).to_string(float_format=lambda v: f"{v:8.2f}"))

    not_executed = sum(skipped.values())
    active = (per_candle["strategia"] != "nessuna").mean() * 100
    print(f"\nBACKTEST (commissioni {params.fee_bps:g} punti base per lato incluse, "
          f"tetto {params.max_fraction * 100:g}% su: {params.cap_mode})")
    print(f"  Operazioni eseguite:   {stats['trades']}")
    print(f"  Segnali saltati:       {not_executed}")
    for reason, label in SKIP_REASONS.items():
        print(f"    {skipped[reason]:>6}  {label}")
    print(f"  Candele sotto soglia:  {100 - active:.1f}% (stato piu' probabile < "
          f"{params.threshold:.2f})")
    if stats["trades"]:
        print(f"  Percentuale vincenti:  {stats['win_rate'] * 100:.1f}%")
        print(f"  R medio netto:         {stats['avg_r']:+.2f}")
        print(f"  Profit factor:         {stats['profit_factor']:.2f}")
        print(f"  Posizione massima:     {stats['max_position']:.1f}% del conto "
              f"(rischio massimo {stats['max_risk']:.2f}%)")
    print(f"  Conto:                 {params.capital:,.0f} -> {stats['final']:,.2f} "
          f"({stats['return'] * 100:+.2f}%)")
    print(f"  Drawdown massimo:      {stats['max_drawdown'] * 100:.2f}% "
          f"(dal {stats['drawdown_from']} al {stats['drawdown_to']})")
    print(f"\nCONFRONTO: stesse regole senza Half-Kelly, ogni segnale eseguito con dimensione "
          f"fissa {params.max_fraction * 100:g}% ({params.cap_mode})")
    print(f"  Operazioni eseguite:   {fixed['trades']}")
    if fixed["trades"]:
        print(f"  Percentuale vincenti:  {fixed['win_rate'] * 100:.1f}%")
        print(f"  R medio netto:         {fixed['avg_r']:+.2f}")
    print(f"  Conto:                 {params.capital:,.0f} -> {fixed['final']:,.2f} "
          f"({fixed['return'] * 100:+.2f}%)")
    print(f"  Drawdown massimo:      {fixed['max_drawdown'] * 100:.2f}%")

    last = per_candle.iloc[-1]
    print(f"\nUltima candela ({last['open_time_utc']}): stato "
          f"{STATE_LABELS[last['stato']]} con probabilita' {last['p_stato']:.2f}")
    if last["strategia"] == "nessuna":
        print("  -> sotto soglia: non fare niente.")
    elif last["segnale"]:
        closed = trades[(trades["strategia"] == last["strategia"])
                        & (trades["motivo_uscita"] != "fine dati")] if len(trades) else trades
        fraction = min(kelly_estimate(closed["r_netto"].tolist() if len(closed) else [],
                                      params)["fraction"], params.max_fraction)
        size = (f"{fraction * 100:.2f}% del conto ({params.cap_mode})" if fraction > 0
                else "zero: Half-Kelly non stimabile o non positivo, quindi nessuna posizione")
        print(f"  -> segnale {last['segnale']}, stop loss a {last['stop_segnale']:,.0f}, "
              f"dimensione {size}.")
    else:
        print(f"  -> strategia '{last['strategia']}' attiva, ma nessun ingresso su questa candela.")

    print(f"\nDecisioni per candela in {signals_path}\nOperazioni in {trades_path}")
    if not args.no_plot:
        plot_path = stem.with_name(stem.name + "_equity.png")
        period = (f"{pd.to_datetime(per_candle['open_time_utc'].iloc[0]):%d/%m/%Y} – "
                  f"{pd.to_datetime(per_candle['open_time_utc'].iloc[-1]):%d/%m/%Y}")
        plot_equity(per_candle, stats, params, plot_path,
                    title=f"Backtest {args.input.stem.replace('_', ' ')} · {period}",
                    reference=fixed_candles, reference_stats=fixed)
        print(f"Curva del capitale in {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Regimi di mercato con un Hidden Markov Model a 4 stati (hmmlearn).

Legge il CSV prodotto da `download_candles.py`, calcola per ogni candela due
feature (rendimento e volatilita' su una finestra mobile), addestra un
GaussianHMM a 4 stati e assegna a ogni stato un nome in base alle sue medie:

    trend_su   -> lo stato con il rendimento medio piu' alto
    trend_giu  -> lo stato con il rendimento medio piu' basso
    squeeze    -> dei due restanti, quello con la volatilita' media piu' bassa
    laterale   -> l'ultimo (rendimento ~0, volatilita' normale)

Scrive un CSV con la probabilita' di ogni stato per ogni candela e un grafico.

Esempi:
    python3 hmm_regimes.py
    python3 hmm_regimes.py --window 24 --causal
    python3 hmm_regimes.py -i data/ETH_15m.csv --no-plot
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

N_STATES = 4
STATE_NAMES = ["trend_su", "trend_giu", "laterale", "squeeze"]
STATE_LABELS = {
    "trend_su": "Trend su",
    "trend_giu": "Trend giù",
    "laterale": "Laterale",
    "squeeze": "Squeeze",
}
# Palette categorica validata (separazione anche per daltonici) su sfondo bianco.
STATE_COLORS = {
    "trend_su": "#00b894",
    "trend_giu": "#ec4647",
    "laterale": "#257de0",
    "squeeze": "#f2a600",
}


def build_features(candles: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rendimento e volatilita' sulla finestra mobile (solo dati passati).

    - ret: rendimento logaritmico cumulato sulle ultime `window` candele
    - vol: deviazione standard dei rendimenti a 1 candela nella stessa finestra

    Sui rendimenti a singola candela l'HMM separa solo livelli di volatilita'
    (le medie dei rendimenti sono tutte ~0): per far emergere i trend serve un
    rendimento misurato su piu' candele.
    """
    log_close = np.log(candles["close"].astype(float))
    step_return = log_close.diff()
    features = pd.DataFrame(
        {
            "ret": log_close.diff(window),
            "vol": step_return.rolling(window).std(),
        }
    )
    return features.dropna()


# Medie iniziali dei quattro regimi, in deviazioni standard di (rendimento,
# log-volatilita'): trend su, trend giu', laterale, squeeze. Sono solo il punto
# di partenza di EM, che poi le sposta dove indicano i dati.
REGIME_PROTOTYPES = np.array([[1.2, 0.3], [-1.2, 0.3], [0.0, 0.0], [0.0, -1.2]])


def fit_hmm(observations: np.ndarray, init: str, n_init: int, seed: int) -> GaussianHMM:
    """Addestra il GaussianHMM a 4 stati.

    La verosimiglianza di questo modello ha molti ottimi locali e EM si ferma
    in quello piu' vicino al punto di partenza, quindi l'inizializzazione conta:

    - "regimi": le medie partono dai quattro regimi attesi. Risultato
      deterministico, con stati che corrispondono a trend / laterale / squeeze.
    - "casuale": `n_init` partenze casuali, si tiene la piu' verosimile. E' la
      scelta puramente statistica, ma tende a trovare stati che ordinano
      soprattutto per livello di volatilita'.
    """
    if init == "regimi":
        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type="full",
            n_iter=500,
            tol=1e-4,
            init_params="c",  # medie, probabilita' iniziali e transizioni le fissiamo noi
            random_state=seed,
        )
        model.means_ = REGIME_PROTOTYPES.copy()
        # hmmlearn estrarrebbe a caso probabilita' iniziali e transizioni: le
        # fissiamo (regimi persistenti) per avere un risultato riproducibile.
        model.startprob_ = np.full(N_STATES, 1 / N_STATES)
        stay = 0.95
        model.transmat_ = np.full((N_STATES, N_STATES), (1 - stay) / (N_STATES - 1))
        np.fill_diagonal(model.transmat_, stay)
        model.fit(observations)
        return model

    best_model, best_score = None, -np.inf
    for offset in range(n_init):
        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type="full",
            n_iter=500,
            tol=1e-4,
            random_state=seed + offset,
        )
        try:
            model.fit(observations)
            score = model.score(observations)
        except ValueError:  # inizializzazione degenere: si passa al seme dopo
            continue
        if np.isfinite(score) and score > best_score:
            best_model, best_score = model, score
    if best_model is None:
        raise RuntimeError("L'addestramento dell'HMM non e' riuscito con nessun seme.")
    return best_model


def name_states(mean_ret: np.ndarray, mean_vol: np.ndarray) -> dict[int, str]:
    """Assegna un nome a ogni stato in base alle medie di rendimento e volatilita'."""
    up = int(np.argmax(mean_ret))
    down = int(np.argmin(mean_ret))
    rest = [k for k in range(N_STATES) if k not in (up, down)]
    squeeze = min(rest, key=lambda k: mean_vol[k])
    lateral = next(k for k in rest if k != squeeze)
    return {up: "trend_su", down: "trend_giu", lateral: "laterale", squeeze: "squeeze"}


def filtered_probabilities(model: GaussianHMM, observations: np.ndarray) -> np.ndarray:
    """Probabilita' causali P(stato_t | dati fino a t), con l'algoritmo forward.

    `model.predict_proba` restituisce invece le probabilita' "smussate", che per
    ogni candela usano anche le candele successive.
    """
    log_emission = model._compute_log_likelihood(observations)
    emission = np.exp(log_emission - log_emission.max(axis=1, keepdims=True))
    probabilities = np.empty_like(emission)
    alpha = model.startprob_ * emission[0]
    probabilities[0] = alpha / alpha.sum()
    for t in range(1, len(emission)):
        alpha = (probabilities[t - 1] @ model.transmat_) * emission[t]
        probabilities[t] = alpha / alpha.sum()
    return probabilities


class RegimeModel:
    """HMM addestrato + standardizzazione + nomi degli stati.

    Si addestra su un insieme di feature e si puo' poi applicare ad altre
    candele (es. addestramento sul passato, probabilita' sulle candele nuove).
    """

    def __init__(self, features: pd.DataFrame, init: str, n_init: int, seed: int):
        # Il modello lavora su rendimento e log-volatilita' standardizzati: la
        # volatilita' e' molto asimmetrica e il logaritmo la rende piu' gaussiana.
        model_input = self._model_input(features)
        self.center = model_input.mean().to_numpy()
        self.scale = model_input.std().to_numpy()
        self.hmm = fit_hmm(self.observations(features), init, n_init, seed)
        # Medie degli stati riportate nelle unita' originali.
        means = self.hmm.means_ * self.scale + self.center
        self.mean_ret, self.mean_vol = means[:, 0], np.exp(means[:, 1])
        self.names = name_states(self.mean_ret, self.mean_vol)

    @staticmethod
    def _model_input(features: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"ret": features["ret"], "log_vol": np.log(features["vol"].clip(lower=1e-12))}
        )

    def observations(self, features: pd.DataFrame) -> np.ndarray:
        return ((self._model_input(features) - self.center) / self.scale).to_numpy()

    def has_trend_states(self, min_separation: float = 0.5) -> bool:
        """True se il modello ha davvero uno stato rialzista e uno ribassista.

        Su campioni lunghi EM a volte converge a una soluzione in cui gli stati
        si distinguono solo per volatilita' e i rendimenti medi sono tutti ~0:
        in quel caso "trend_su" e "trend_giu" sarebbero nomi senza contenuto.
        Si richiede che i rendimenti medi estremi distino da zero almeno
        `min_separation` deviazioni standard del rendimento.
        """
        standardized_returns = self.hmm.means_[:, 0]
        return bool(
            standardized_returns.max() >= min_separation
            and standardized_returns.min() <= -min_separation
        )

    def probabilities(self, features: pd.DataFrame, causal: bool) -> pd.DataFrame:
        """Probabilita' di ogni stato per candela, colonne `p_<nome stato>`."""
        observations = self.observations(features)
        raw = (
            filtered_probabilities(self.hmm, observations)
            if causal
            else self.hmm.predict_proba(observations)
        )
        columns = {f"p_{name}": raw[:, index] for index, name in self.names.items()}
        table = pd.DataFrame(columns, index=features.index)
        return table[[f"p_{name}" for name in STATE_NAMES]]


def summarize(
    model: GaussianHMM,
    names: dict[int, str],
    mean_ret: np.ndarray,
    mean_vol: np.ndarray,
    states: pd.Series,
    window: int,
) -> pd.DataFrame:
    rows = []
    for index, name in names.items():
        stay = model.transmat_[index, index]
        rows.append(
            {
                "stato": name,
                f"rend_medio_{window}c_%": mean_ret[index] * 100,
                "vol_media_%": mean_vol[index] * 100,
                "quota_candele_%": (states == name).mean() * 100,
                "durata_media_candele": 1 / (1 - stay) if stay < 1 else np.inf,
            }
        )
    table = pd.DataFrame(rows).set_index("stato")
    return table.loc[STATE_NAMES]


def plot_regimes(result: pd.DataFrame, path: Path, title: str, subtitle: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ink, muted, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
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

    times = pd.to_datetime(result["open_time_ms"], unit="ms", utc=True)
    fig, axes = plt.subplots(
        2 + N_STATES,
        1,
        figsize=(12, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.28, 1, 1, 1, 1], "hspace": 0.16},
    )
    price_ax, strip_ax, *prob_axes = axes

    # Prezzo
    price_ax.plot(times, result["close"], color=ink, linewidth=1.1)
    price_ax.set_ylabel("Prezzo di chiusura (USD)", color=muted)
    price_ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}".replace(",", "."))
    price_ax.grid(axis="y", color=grid, linewidth=0.8)
    price_ax.set_axisbelow(True)

    # Striscia dello stato piu' probabile
    codes = result["stato"].map({name: i for i, name in enumerate(STATE_NAMES)}).to_numpy()
    edges = mdates.date2num(times)
    step = float(np.median(np.diff(edges)))
    strip_ax.pcolormesh(
        np.append(edges, edges[-1] + step),
        [0, 1],
        codes[np.newaxis, :],
        cmap=ListedColormap([STATE_COLORS[name] for name in STATE_NAMES]),
        vmin=-0.5,
        vmax=N_STATES - 0.5,
        shading="flat",
        rasterized=True,
    )
    strip_ax.set_yticks([])
    strip_ax.set_ylabel(
        "Stato più\nprobabile", color=muted, rotation=0, ha="right", va="center", fontsize=8
    )

    # Probabilita' di ogni stato (un pannello per stato)
    for ax, name in zip(prob_axes, STATE_NAMES):
        probability = result[f"p_{name}"].to_numpy()
        ax.fill_between(times, 0, probability, color=STATE_COLORS[name], linewidth=0, step="post")
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0%", "50%", "100%"])
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        share = (result["stato"] == name).mean() * 100
        ax.set_ylabel(
            f"{STATE_LABELS[name]}\n{share:.0f}% delle candele".replace(".", ","),
            color=ink,
            rotation=0,
            ha="right",
            va="center",
            fontsize=9,
        )

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    for ax in (strip_ax,):
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)

    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    prob_axes[-1].xaxis.set_major_locator(locator)
    prob_axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    prob_axes[-1].set_xlabel("Data (UTC)", color=muted)
    price_ax.set_xlim(times.iloc[0], times.iloc[-1])

    fig.align_ylabels(prob_axes)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.07)
    fig.text(0.15, 0.955, title, fontsize=14, fontweight="bold", color=ink, ha="left")
    fig.text(0.15, 0.925, subtitle, fontsize=9.5, color=muted, ha="left")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HMM a 4 stati su rendimenti e volatilita' delle candele."
    )
    parser.add_argument(
        "-i", "--input", type=Path, default=Path("data/BTC_5m.csv"),
        help="CSV delle candele (default: data/BTC_5m.csv)",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="CSV con le probabilita' (default: <input>_regimes.csv)",
    )
    parser.add_argument(
        "--plot", type=Path, help="PNG del grafico (default: <input>_regimes.png)"
    )
    parser.add_argument("--no-plot", action="store_true", help="non genera il grafico")
    parser.add_argument(
        "--window", type=int, default=48,
        help="candele della finestra per rendimento e volatilita' (default: 48 = 4 ore a 5m)",
    )
    parser.add_argument(
        "--causal", action="store_true",
        help="probabilita' che usano solo i dati fino a ogni candela (forward), "
        "invece di quelle smussate su tutto il campione",
    )
    parser.add_argument(
        "--init", choices=["regimi", "casuale"], default="regimi",
        help="punto di partenza di EM: 'regimi' (deterministico, medie iniziali sui "
        "quattro regimi) o 'casuale' (migliore di --n-init partenze casuali)",
    )
    parser.add_argument(
        "--n-init", type=int, default=30,
        help="partenze casuali tra cui scegliere con --init casuale (default: 30)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seme casuale (default: 0)")
    parser.add_argument(
        "--tail", type=int, default=12,
        help="quante delle ultime candele stampare a video (default: 12)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)

    if not args.input.exists():
        print(
            f"Errore: {args.input} non esiste. Esegui prima download_candles.py.",
            file=sys.stderr,
        )
        return 1
    if args.window < 2:
        print("Errore: --window deve essere almeno 2.", file=sys.stderr)
        return 2

    candles = pd.read_csv(args.input).sort_values("open_time_ms").reset_index(drop=True)
    features = build_features(candles, args.window)
    if len(features) < 50 * N_STATES:
        print(
            f"Errore: servono piu' candele (ne restano {len(features)} dopo la finestra "
            f"di {args.window}).",
            file=sys.stderr,
        )
        return 1

    regime_model = RegimeModel(features, args.init, args.n_init, args.seed)
    model, names = regime_model.hmm, regime_model.names
    mean_ret, mean_vol = regime_model.mean_ret, regime_model.mean_vol
    observations = regime_model.observations(features)
    if not model.monitor_.converged:
        print("Attenzione: EM non e' arrivato a convergenza.", file=sys.stderr)

    probabilities = regime_model.probabilities(features, args.causal)
    kept = candles.loc[features.index]
    result = pd.DataFrame(
        {
            "open_time_ms": kept["open_time_ms"].to_numpy(),
            "open_time_utc": kept["open_time_utc"].to_numpy(),
            "close": kept["close"].to_numpy(),
            "ret": features["ret"].to_numpy(),
            "vol": features["vol"].to_numpy(),
        }
    )
    probability_columns = list(probabilities.columns)
    for column in probability_columns:
        result[column] = probabilities[column].to_numpy()
    result = result[
        ["open_time_ms", "open_time_utc", "close", "ret", "vol", *probability_columns]
    ]
    result.insert(
        5, "stato", result[probability_columns].idxmax(axis=1).str.removeprefix("p_")
    )

    stem = args.input.with_suffix("")
    output = args.output or stem.with_name(stem.name + "_regimes.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, float_format="%.6g")

    summary = summarize(model, names, mean_ret, mean_vol, result["stato"], args.window)
    kind = "causali (forward)" if args.causal else "smussate (forward-backward)"
    pd.set_option("display.width", 200)
    print(f"Candele usate: {len(result)} (finestra {args.window} candele), "
          f"log-verosimiglianza {model.score(observations):.1f}\n")
    print("Medie degli stati e nome assegnato:")
    print(summary.to_string(float_format=lambda v: f"{v:8.3f}"))
    if mean_ret[[k for k, n in names.items() if n == "trend_su"][0]] <= 0:
        print("\nAttenzione: nessuno stato ha rendimento medio positivo; "
              "'trend_su' e' solo il meno negativo.", file=sys.stderr)
    if mean_ret[[k for k, n in names.items() if n == "trend_giu"][0]] >= 0:
        print("\nAttenzione: nessuno stato ha rendimento medio negativo; "
              "'trend_giu' e' solo il meno positivo.", file=sys.stderr)

    order = [k for name in STATE_NAMES for k, n in names.items() if n == name]
    transitions = pd.DataFrame(
        model.transmat_[np.ix_(order, order)], index=STATE_NAMES, columns=STATE_NAMES
    )
    print("\nMatrice di transizione (riga = stato attuale, colonna = stato successivo):")
    print(transitions.to_string(float_format=lambda v: f"{v:6.3f}"))

    if args.tail > 0:
        print(f"\nUltime {args.tail} candele, probabilita' {kind}:")
        shown = result.tail(args.tail)[["open_time_utc", "close", "stato", *probability_columns]]
        print(shown.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nProbabilita' per ogni candela salvate in {output}")

    if not args.no_plot:
        plot_path = args.plot or stem.with_name(stem.name + "_regimes.png")
        hours = args.window * (candles["open_time_ms"].diff().median() / 3_600_000)
        plot_regimes(
            result,
            plot_path,
            title=f"{args.input.stem.replace('_', ' ')} · regimi di mercato, HMM a 4 stati",
            subtitle=(
                f"Probabilità {kind} di ogni stato per candela · rendimento e volatilità "
                f"su {args.window} candele ({hours:g} h)"
            ),
        )
        print(f"Grafico salvato in {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

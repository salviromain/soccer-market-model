"""Betting backtest (Day 13): does the model's disagreement with the market make money?

A bet is placed when probability x price exceeds 1 + min_edge (at most one bet per match
and market: the biggest edge). Stakes are fractional Kelly, capped. Measured:

- CLV (closing-line value): price taken x de-vigged closing probability - 1. Positive on
  average means we beat the closing price; far less noisy than profit, so it is the main test.
- ROI: profit / amount staked, with a bootstrap interval over bets.
- Drawdown: worst peak-to-trough fall of a bankroll staking the Kelly fractions, compounding.

The rules are pre-registered in config/betting_rule.yaml before the test seasons are opened.
The best pre-closing price assumes every bookmaker and no limits: optimistic, so a control
rule with no model, and the same control at one real bookmaker (Bet365), sit alongside.

Writes docs/betting_backtest.md and docs/figures/betting_bankroll.png.
Run: uv run python -m soccer_model.evaluation.betting
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from soccer_model.evaluation.compare import (  # noqa: E402
    BLEND_PATH,
    MARKET_PATH,
    P12,
    POU,
    pre_closing,
)
from soccer_model.evaluation.report import TEXT, TEXT_2, _style, paired_bootstrap  # noqa: E402
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH  # noqa: E402
from soccer_model.models.walk_forward import (  # noqa: E402
    DEV_SEASONS,
    SELECTION_SEASONS,
    TEST_SEASONS,
)

RULES_PATH = Path("config/betting_rule.yaml")
REPORT = Path("docs/betting_backtest.md")
FIGURE = Path("docs/figures/betting_bankroll.png")
GROUPS = {"Development": DEV_SEASONS, "Selection": SELECTION_SEASONS}
SEED = 20261214

# outcome, price-column suffix, result code (None: decided by total goals)
MARKETS = {
    "1x2": [("home", "h", "H"), ("draw", "d", "D"), ("away", "a", "A")],
    "ou": [("over", "over", None), ("under", "under", None)],
}
MARKET_NAMES = {"1x2": "1X2", "ou": "Over/Under 2.5"}
PRICE_PREFIX = {"best": "best_pre", "b365": "b365_pre"}
# Figure colours: categorical slots 1-3 of the validated palette, in this fixed order.
RULE_COLORS = {"model": "#257de0", "shopping": "#f47230", "shopping_bet365": "#00b894"}


@dataclass(frozen=True)
class Rule:
    name: str = "model"
    role: str = "primary"
    probabilities: str = "blend"  # blend | market_pre
    price: str = "best"  # best | b365
    markets: tuple[str, ...] = ("1x2",)
    min_edge: float = 0.05
    min_odds: float = 1.01
    max_odds: float = 10.0
    kelly_fraction: float = 0.25
    max_stake: float = 0.02  # share of bankroll per bet

    def as_dict(self) -> dict:
        d = asdict(self)
        d["markets"] = list(self.markets)
        return d


def load_rules(path: Path = RULES_PATH) -> list[Rule]:
    spec = yaml.safe_load(Path(path).read_text())
    rules = []
    for r in spec["rules"]:
        r = dict(r)
        r["markets"] = tuple(r["markets"])
        rules.append(Rule(**r))
    return rules


# ---------------------------------------------------------------- bets


def candidates(
    probs: pd.DataFrame, matches: pd.DataFrame, close: pd.DataFrame, price: str = "best"
) -> pd.DataFrame:
    """Every (match, outcome) priced, with the bet price, the fair closing probability (for
    CLV) and whether it won. All frames are indexed by match_id."""
    ids = probs.index.intersection(matches.index)
    m = matches.loc[ids]
    close = close.reindex(ids)
    total = m["home_goals"] + m["away_goals"]
    prefix = PRICE_PREFIX[price]
    rows = []
    for market, outcomes in MARKETS.items():
        for outcome, code, result in outcomes:
            won = (m["result"] == result) if result else (total > 2.5) == (outcome == "over")
            rows.append(
                pd.DataFrame(
                    {
                        "match_id": ids,
                        "date": m["date"].to_numpy(),
                        "season": m["season"].to_numpy(),
                        "div": m["div"].to_numpy(),
                        "market": market,
                        "outcome": outcome,
                        "p": probs.loc[ids, f"p_{outcome}"].to_numpy(dtype=float),
                        "price": m[f"{prefix}_{code}"].to_numpy(dtype=float),
                        "p_close": close[f"p_{outcome}"].to_numpy(dtype=float),
                        "won": won.to_numpy(),
                    }
                )
            )
    out = pd.concat(rows, ignore_index=True)
    return out[(out["price"] > 1) & out["p"].notna()].reset_index(drop=True)


def select(cands: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    """Bets the rule places, with Kelly stakes (share of bankroll), profit and CLV."""
    c = cands[cands["market"].isin(rule.markets)].copy()
    c["edge"] = c["p"] * c["price"] - 1
    c = c[
        (c["edge"] > rule.min_edge) & (c["price"] >= rule.min_odds) & (c["price"] <= rule.max_odds)
    ]
    c = c.sort_values("edge", ascending=False, kind="stable")
    c = c.drop_duplicates(["match_id", "market"])
    kelly = c["edge"] / (c["price"] - 1)
    c["stake"] = np.minimum(rule.kelly_fraction * kelly, rule.max_stake)
    c["profit"] = np.where(c["won"], c["stake"] * (c["price"] - 1), -c["stake"])
    c["clv"] = c["price"] * c["p_close"] - 1
    return c.sort_values(["date", "match_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- measures


def ratio_bootstrap(profit, stake, n_boot=2000, seed=SEED) -> tuple[float, float, float]:
    """ROI = sum(profit) / sum(stake) with a percentile bootstrap over bets."""
    profit, stake = np.asarray(profit, float), np.asarray(stake, float)
    if len(profit) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    rois = np.empty(n_boot)
    for start in range(0, n_boot, 250):
        k = min(250, n_boot - start)
        idx = rng.integers(0, len(profit), size=(k, len(profit)))
        rois[start : start + k] = profit[idx].sum(axis=1) / stake[idx].sum(axis=1)
    lo, hi = np.quantile(rois, [0.025, 0.975])
    return float(profit.sum() / stake.sum()), float(lo), float(hi)


def bankroll_path(bets: pd.DataFrame) -> pd.Series:
    """Compounding bankroll (start 1): each day's stakes are shares of that day's bankroll."""
    daily = bets.groupby("date")["profit"].sum()
    return (1 + daily).cumprod()


def max_drawdown(path: pd.Series) -> float:
    if path.empty:
        return 0.0
    values = np.r_[1.0, path.to_numpy()]
    return float(1 - (values / np.maximum.accumulate(values)).min())


def evaluate(bets: pd.DataFrame) -> dict:
    n = len(bets)
    if n == 0:
        return {"bets": 0}
    with_close = bets["clv"].dropna().to_numpy()
    path = bankroll_path(bets)
    return {
        "bets": n,
        "avg_odds": float(bets["price"].mean()),
        "avg_edge": float(bets["edge"].mean()),
        "hit_rate": float(bets["won"].mean()),
        "roi": ratio_bootstrap(bets["profit"], bets["stake"]),
        "clv": paired_bootstrap(with_close, seed=SEED) if len(with_close) else None,
        "clv_bets": len(with_close),
        "clv_positive_share": float((with_close > 0).mean()) if len(with_close) else np.nan,
        "final_bankroll": float(path.iloc[-1]),
        "max_drawdown": max_drawdown(path),
    }


# ---------------------------------------------------------------- data


def load_inputs(matches_path: Path = MATCHES_PATH) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Usable matches, the two probability sources and the fair closing line."""
    matches = pd.read_parquet(matches_path)
    matches = matches[matches["exclude_reason"].isna()].set_index("match_id")
    market = pd.read_parquet(MARKET_PATH).set_index("match_id")
    close = pd.DataFrame(index=market.index)
    for cols, source in ((P12, "source_1x2"), (POU, "source_ou")):
        for c in cols:
            close[c] = market[c].where(market[source].notna())
    blend = pd.read_parquet(BLEND_PATH).set_index("match_id")
    market_pre = pre_closing(matches).loc[blend.index.intersection(matches.index)]
    return matches, {"blend": blend, "market_pre": market_pre}, close


def run(
    rules, matches, probs, close, seasons, open_test: bool = False
) -> dict[tuple[str, str], pd.DataFrame]:
    """Bets per (rule, market) on the given seasons; markets are bet and scored separately."""
    if set(seasons) & set(TEST_SEASONS) and not open_test:
        raise ValueError("test seasons are locked until Day 14 (pass open_test=True)")
    out = {}
    cache = {}
    for rule in rules:
        key = (rule.probabilities, rule.price)
        if key not in cache:
            cache[key] = candidates(probs[rule.probabilities], matches, close, rule.price)
        c = cache[key]
        c = c[c["season"].isin(seasons)]
        for market in rule.markets:
            out[(rule.name, market)] = select(c, Rule(**{**rule.as_dict(), "markets": (market,)}))
    return out


def sensitivity(matches, probs, close) -> pd.DataFrame:
    """The model rule's neighbours (1X2): what was seen before the rule was chosen."""
    c = candidates(probs["blend"], matches, close, "best")
    rows = []
    for min_edge in (0.02, 0.05, 0.10):
        for max_odds in (4.0, 10.0):
            rule = Rule(markets=("1x2",), min_edge=min_edge, max_odds=max_odds)
            row = {"min_edge": min_edge, "max_odds": max_odds}
            for group, seasons in GROUPS.items():
                e = evaluate(select(c[c["season"].isin(seasons)], rule))
                row[f"{group} bets"] = e["bets"]
                row[f"{group} roi"] = e["roi"][0]
                row[f"{group} clv"] = e["clv"][0]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report


def results_table(bets: dict, group: str) -> pd.DataFrame:
    rows = []
    for (rule, market), b in bets.items():
        rows.append({"group": group, "rule": rule, "market": market, **evaluate(b)})
    return pd.DataFrame(rows)


def bankroll_figure(
    bets_by_group: dict,
    path: Path = FIGURE,
    title: str = "1X2 bankroll, quarter Kelly capped at 2% a bet (2015/16 to 2023/24, no 2020/21)",
) -> None:
    """1X2 bankroll (log scale) of each rule, season groups in order."""
    fig, ax = plt.subplots(figsize=(10, 4.4), facecolor="white")
    _style(ax)
    ax.set_yscale("log")
    ax.axhline(1.0, color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    labels = {
        "model": "Model (blend), best price",
        "shopping": "No model, best price",
        "shopping_bet365": "No model, Bet365 price",
    }
    for rule, color in RULE_COLORS.items():
        bets = pd.concat(g[(rule, "1x2")] for g in bets_by_group.values())
        p = bankroll_path(bets)
        ax.plot(p.index, p.to_numpy(), color=color, linewidth=2, label=labels[rule], zorder=3)
        ax.annotate(
            f"{p.iloc[-1]:.2g}x",
            (p.index[-1], p.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    if "Selection" in bets_by_group:
        start = bets_by_group["Selection"][("model", "1x2")]["date"].min()
        ax.axvline(start, color=TEXT_2, linewidth=0.8, zorder=1)
        ax.text(start, ax.get_ylim()[1], "  selection seasons", va="top", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Bankroll (start = 1, log scale)", color=TEXT_2, fontsize=9)
    ax.set_title(
        title,
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _ci(t, pct=True) -> str:
    if t is None:
        return "n/a"
    f = "{:+.1%}" if pct else "{:+.4f}"
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def _results_md(t: pd.DataFrame) -> list[str]:
    lines = [
        "| Seasons | Rule | Market | Bets | Avg odds | Won | ROI [95% CI] | CLV [95% CI] "
        "| CLV > 0 | Final bankroll | Max drawdown |",
        "|---|---|---|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for _, r in t.iterrows():
        if r["bets"] == 0:
            continue
        lines.append(
            f"| {r['group']} | {r['rule']} | {MARKET_NAMES[r['market']]} | {r['bets']:,} | "
            f"{r['avg_odds']:.2f} | {r['hit_rate']:.0%} | {_ci(r['roi'])} | {_ci(r['clv'])} | "
            f"{r['clv_positive_share']:.0%} | {r['final_bankroll']:.3g} | "
            f"{r['max_drawdown']:.0%} |"
        )
    return lines


def render(results: pd.DataFrame, sens: pd.DataFrame, rules: list[Rule]) -> str:
    md = [
        "# Betting backtest: does the model beat the bookmakers?",
        "",
        "Generated by `soccer_model.evaluation.betting`. Development seasons 2015/16 to 2021/22 "
        "(no 2020/21) and selection seasons 2022/23 and 2023/24 only. The test seasons "
        "(2024/25, 2025/26) stay closed until Day 14, which runs the rules in "
        "[config/betting_rule.yaml](../config/betting_rule.yaml) once, unchanged.",
        "",
        "## How a bet works",
        "",
        "- **Edge** = probability x decimal price - 1. Bet when the edge is above the "
        "threshold, at most one outcome per match and market (the biggest edge).",
        "- **Stake**: quarter Kelly (a quarter of edge / (price - 1)), capped at 2% of the "
        "bankroll a bet. The bankroll compounds day by day.",
        "- **CLV** (closing-line value) = price taken x fair closing probability - 1. The "
        "main test: a bettor who keeps beating the closing price is ahead of the market, "
        "and CLV needs far fewer bets than profit to tell skill from luck.",
        "- **Price**: the best pre-closing price across all bookmakers (Football-Data's "
        "maximum). That is optimistic: it assumes accounts everywhere, no limits, and that "
        "the odd outlier quote was really available.",
        "",
        "## The pre-registered rules",
        "",
        "| Rule | Role | Probabilities | Price | Markets | Min edge | Odds | Stake |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for r in rules:
        md.append(
            f"| {r.name} | {r.role} | {r.probabilities} | {r.price} | "
            f"{', '.join(MARKET_NAMES[m] for m in r.markets)} | {r.min_edge:.0%} | "
            f"{r.min_odds:g} to {r.max_odds:g} | {r.kelly_fraction:g} Kelly, max "
            f"{r.max_stake:.0%} |"
        )
    md += [
        "",
        "`blend` is the final model (docs/model_comparison.md). `market_pre` is the "
        "pre-closing line itself, de-vigged: the controls use no model at all and bet "
        "wherever one bookmaker's price beats the market's fair price.",
        "",
        "## Results",
        "",
        *_results_md(results),
        "",
        "![1X2 bankroll by rule](figures/betting_bankroll.png)",
        "",
        "The figure runs development and selection seasons as one bankroll; the table "
        "restarts at 1 for each. The flat stretch is 2020/21, dropped (no crowds).",
        "",
        "## What the model rule's neighbours did (1X2, best price)",
        "",
        "Seen before choosing; every version loses, and the differences are within the noise.",
        "",
        "| Min edge | Max odds | Dev bets | Dev ROI | Dev CLV | Sel bets | Sel ROI | Sel CLV |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in sens.iterrows():
        md.append(
            f"| {r['min_edge']:.0%} | {r['max_odds']:g} | {int(r['Development bets']):,} | "
            f"{r['Development roi']:+.1%} | {r['Development clv']:+.2%} | "
            f"{int(r['Selection bets']):,} | {r['Selection roi']:+.1%} | "
            f"{r['Selection clv']:+.2%} |"
        )
    md += [
        "",
        "## Reading it",
        "",
        "- **The model does not beat the market.** Its bets lose money in both markets. "
        "Capped 1X2 bets beat the close by a hair on the development seasons, not on the "
        "selection seasons; O/U bets never do. That matches the Day 12 "
        "information test: once the pre-closing line is known, the model adds nothing. "
        "When the model disagrees with the market, the market is usually right.",
        "- **Long shots hurt most.** Big disagreements on outsiders are mostly the model "
        "missing what the market knows (injuries, rotation, motivation), so the "
        "pre-registered rule caps odds at 4.0.",
        "- **Price shopping, not forecasting, is where the paper profit is.** With no model "
        "at all, the best price across bookmakers often beats the market's own fair price "
        "and even the closing line. At Bet365 alone this nearly vanishes: the profit sits in "
        "the single most generous quote out of dozens, which in practice may be stale, "
        "limited to small stakes, or close the account of a winning customer.",
        "- **Kelly on a losing rule** drains the bankroll: the compounding figure shows how "
        "fast a few percent of negative ROI adds up over thousands of bets.",
        "",
        "## Caveats",
        "",
        "- Football-Data records pre-closing prices once (around Friday afternoon for "
        "weekend games, Tuesday for midweek): a real bettor would see other prices.",
        "- ROI intervals resample bets as if independent; bets on the same day share news "
        "and weather, so the true uncertainty is a little wider.",
        "- Over/Under CLV needs a closing O/U line: available from 2019/20 only.",
        "- Several bets on the same day all stake shares of that morning's bankroll; there is "
        "no cap on a day's total exposure.",
        "",
    ]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rules", type=Path, default=RULES_PATH)
    args = parser.parse_args(argv)
    rules = load_rules(args.rules)
    matches, probs, close = load_inputs()
    bets = {g: run(rules, matches, probs, close, s) for g, s in GROUPS.items()}
    results = pd.concat([results_table(b, g) for g, b in bets.items()], ignore_index=True)
    sens = sensitivity(matches, probs, close)
    bankroll_figure(bets)
    REPORT.write_text(render(results, sens, rules))
    with pd.option_context("display.width", 200):
        print(results[["group", "rule", "market", "bets", "roi", "clv", "final_bankroll"]])
    print(f"wrote {REPORT}, {FIGURE}")


if __name__ == "__main__":
    main()

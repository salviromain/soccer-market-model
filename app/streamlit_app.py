"""Public dashboard: can a model beat the football betting market?

Reads only the small summaries in app/exports/ (written by soccer_model.dashboard.export).
Run locally: uv run --group app streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

EXPORTS = Path(__file__).parent / "exports"
REPO = "https://github.com/salviromain/soccer-market-model"
DOCS = f"{REPO}/blob/main/docs"

# Validated categorical palette (same as the report figures), fixed order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#9c9c9c"
LEAGUES = ["EPL", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]
RULES = {
    "model": "Model (final blend), best price",
    "shopping": "No model, best price",
    "shopping_bet365": "No model, Bet365 price",
}
MARKETS = {"1x2": "1X2 (home / draw / away)", "ou": "Over/Under 2.5 goals"}


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(EXPORTS / f"{name}.parquet")


@st.cache_data
def meta() -> dict:
    return json.loads((EXPORTS / "meta.json").read_text())


def _style(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_axis(gridColor="#e6e6e6", labelColor="#666666", titleColor="#666666")
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None, labelColor="#191919", labelLimit=320)
    )


# ---------------------------------------------------------------- pages


def season_page() -> None:
    m = meta()
    st.title(f"{m['season']}: who wins the league?")
    st.caption(
        f"Results up to {pd.Timestamp(m['results_up_to']):%d %B %Y}. The rest of each season "
        "is played 20,000 times with the xG Dixon-Coles model."
    )
    league = st.segmented_control("League", LEAGUES, default="EPL", label_visibility="collapsed")
    t = load("season")
    g = t[t["league"] == (league or "EPL")].sort_values(["exp_pts", "pts"], ascending=False)
    pct = g[["p_title", "p_top4", "p_bottom3"]] * 100  # table shows whole percentages
    table = g.assign(**{f"{c}_pct": pct[c] for c in pct})

    contenders = g[g["p_title"] >= 0.01].sort_values("p_title", ascending=False)
    bars = (
        alt.Chart(contenders)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X(
                "p_title:Q",
                title="Chance of winning the league",
                axis=alt.Axis(format="%", tickCount=5),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("team:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("team:N", title="Team"),
                alt.Tooltip("p_title:Q", title="Title", format=".1%"),
                alt.Tooltip("pts:Q", title="Points now"),
                alt.Tooltip("exp_pts:Q", title="Expected points", format=".0f"),
            ],
        )
    )
    labels = bars.mark_text(align="left", dx=4, color="#191919").encode(
        text=alt.Text("p_title:Q", format=".0%")
    )
    st.altair_chart(_style((bars + labels).properties(height=34 * len(contenders) + 30)),
                    width="stretch")  # fmt: skip

    pcol = st.column_config.ProgressColumn
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=35 * len(g) + 38,
        column_order=["team", "played", "pts", "gd", "exp_pts", "p_title_pct", "p_top4_pct",
                      "p_bottom3_pct"],
        column_config={
            "team": "Team",
            "played": "Played",
            "pts": "Points",
            "gd": st.column_config.NumberColumn("GD", format="%+d"),
            "exp_pts": st.column_config.NumberColumn("Expected points", format="%.0f"),
            "p_title_pct": pcol("Title", format="%.0f%%", min_value=0, max_value=100),
            "p_top4_pct": pcol("Top 4", format="%.0f%%", min_value=0, max_value=100),
            "p_bottom3_pct": pcol("Bottom 3", format="%.0f%%", min_value=0, max_value=100),
        },
    )  # fmt: skip
    with st.expander("Can these chances be trusted?"):
        st.markdown(
            "Every past season from 2015/16 to 2025/26 was stopped at a quarter, half and three "
            "quarters of the way, and the rest simulated. Events the simulator gave 25 to 50% "
            "happened about a third of the time; it beat a no-model baseline (every team "
            "equally strong) by about a fifth in log loss, and halfway through a season it "
            "missed final points by about 6, against 9 for the baseline. "
            f"[Full check]({DOCS}/season_simulation.md)."
        )


def market_page() -> None:
    st.title("Model vs the betting market")
    st.caption(
        f"Locked test: {meta()['test_seasons']}, opened once after every model and betting "
        "rule was fixed. Each forecast uses only matches played before kick-off."
    )
    scores, bets = load("scores"), load("bets")
    blend = scores[(scores["group"] == "Test") & (scores["forecaster"] == "Blend (final model)")]
    b = blend.iloc[0]
    model_1x2 = bets[(bets["rule"] == "model") & (bets["market"] == "1x2")].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Accuracy gap to the closing odds",
        f"{b['vs_close']:+.3f}",
        help="1X2 log loss, model minus market. 0 = as good as the market. Target: 0.01 to 0.02.",
    )
    c2.metric(
        "Model's bets, return per $ staked",
        f"{model_1x2['roi']:+.1%}",
        help="Pre-registered rule, 1X2, best available price, quarter Kelly stakes.",
    )
    c3.metric("$100 betting on 1X2 ends at", f"${100 * model_1x2['final_bankroll']:.2f}")

    st.subheader("How close is each model to the market?")
    st.caption("1X2 log loss, lower is better. The market's closing odds are the bar to beat.")
    pivot = scores.pivot_table(index="forecaster", columns="group", values="log_loss", sort=False)
    st.dataframe(
        pivot[["Development", "Selection", "Test"]].rename_axis("Forecaster").reset_index(),
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in pivot.columns},
    )

    st.subheader("Are its probabilities honest?")
    rel = load("reliability")
    outcome = st.segmented_control(
        "Outcome", list(rel["outcome"].unique()), default="Draw", label_visibility="collapsed"
    )
    r = rel[rel["outcome"] == (outcome or "Draw")]
    lo = min(r["forecast"].min(), r["observed"].min()) - 0.02
    hi = max(r["forecast"].max(), r["observed"].max()) + 0.02
    scale = alt.Scale(domain=[max(0, lo), min(1, hi)])
    diag = (
        alt.Chart(pd.DataFrame({"x": [max(0, lo), min(1, hi)]}))
        .mark_line(color=GREY, strokeDash=[4, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=scale), y=alt.Y("x:Q", scale=scale))
    )
    color = alt.Color(
        "forecaster:N",
        scale=alt.Scale(domain=["Blend (final model)", "Market, closing"], range=[BLUE, ORANGE]),
    )
    curve = (
        alt.Chart(r)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=70, filled=True))
        .encode(
            x=alt.X("forecast:Q", title="Forecast probability", scale=scale,
                    axis=alt.Axis(format="%", tickCount=6)),
            y=alt.Y("observed:Q", title="How often it happened", scale=scale,
                    axis=alt.Axis(format="%", tickCount=6)),
            color=color,
            tooltip=[
                alt.Tooltip("forecaster:N", title="Who"),
                alt.Tooltip("forecast:Q", title="Forecast", format=".1%"),
                alt.Tooltip("observed:Q", title="Happened", format=".1%"),
                alt.Tooltip("n:Q", title="Matches"),
            ],
        )
    )  # fmt: skip
    st.altair_chart(_style((diag + curve).properties(width=560, height=440)))
    st.caption(
        "Each dot is a tenth of the matches, sorted by forecast. On the dashed line = honest."
    )

    st.subheader("Does betting on it make money?")
    market = st.segmented_control(
        "Market", list(MARKETS), default="1x2", format_func=MARKETS.get,
        label_visibility="collapsed",
    )  # fmt: skip
    path = load("bankroll")
    path = path[path["market"] == (market or "1x2")].assign(rule=lambda d: d["rule"].map(RULES))
    lines = (
        alt.Chart(path)
        .mark_line(strokeWidth=2, interpolate="step-after")
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("bankroll:Q", title="Bankroll (start = 1, log scale)",
                    scale=alt.Scale(type="log"),
                    axis=alt.Axis(values=[0.05, 0.1, 0.2, 0.5, 1, 2], format="~g")),
            color=alt.Color("rule:N", scale=alt.Scale(domain=list(RULES.values()),
                                                      range=[BLUE, ORANGE, AQUA])),
            tooltip=[
                alt.Tooltip("rule:N", title="Rule"),
                alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                alt.Tooltip("bankroll:Q", title="Bankroll", format=".2f"),
            ],
        )
    )  # fmt: skip
    st.altair_chart(_style(lines.properties(height=360)), width="stretch")
    t = bets[bets["market"] == (market or "1x2")].assign(rule=lambda d: d["rule"].map(RULES))
    st.dataframe(
        t,
        hide_index=True,
        width="stretch",
        column_order=["rule", "bets", "avg_odds", "roi", "roi_lo", "roi_hi", "clv",
                      "final_bankroll"],
        column_config={
            "rule": "Rule",
            "bets": "Bets",
            "avg_odds": st.column_config.NumberColumn("Avg odds", format="%.2f"),
            "roi": st.column_config.NumberColumn("Return", format="percent"),
            "roi_lo": st.column_config.NumberColumn("Return, low (95%)", format="percent"),
            "roi_hi": st.column_config.NumberColumn("Return, high (95%)", format="percent"),
            "clv": st.column_config.NumberColumn("Beat the close by", format="percent"),
            "final_bankroll": st.column_config.NumberColumn("Bankroll at the end",
                                                            format="%.2f"),
        },
    )  # fmt: skip
    st.markdown(
        "**Reading it.** The model's bets get worse prices than the closing line and lose. "
        "The no-model rule, which only shops for the best price across all bookmakers, beats "
        "the close, but at a single real bookmaker (Bet365) it finds almost nothing: the paper "
        "profit is price differences between bookmakers, not forecasting skill. "
        f"[Pre-registered rules]({REPO}/blob/main/config/betting_rule.yaml) · "
        f"[full results]({DOCS}/test_results.md)."
    )


def about_page() -> None:
    st.title("How it was built")
    st.markdown(
        f"""
**Question.** Can a statistical model price football matches as well as the betting market,
and can it make money against it? Big five European leagues, 2014/15 to 2025/26, about
19,000 matches.

**Models.**
- *Dixon-Coles*: attack and defence ratings per team, weighted towards recent matches,
  fitted to a mix of goals and expected goals (xG).
- *XGBoost*: Poisson goals per team from Elo, recent xG and shot form, rest days
  (including European games) and what is still at stake in the league table.
- The final model averages the two. Both give a full scoreline grid, so 1X2 and
  Over/Under 2.5 come from the same numbers.

**How I tried not to fool myself.**
- Every forecast uses only matches before kick-off (walk-forward), with tests that edit
  future results and check that earlier forecasts do not move.
- Development seasons chose the design, selection seasons chose between models, and the
  test seasons stayed locked until the end and were opened once.
- The betting rule was committed before the test was opened.
- The bar is the de-vigged closing line of a sharp bookmaker (Pinnacle, then Betfair
  Exchange), and bets are judged on whether they beat that line.

**Findings.** The final model is about 0.011 log loss behind the closing odds on the test
seasons (target 0.01 to 0.02) and well calibrated, but it adds nothing the market does not
already know, and a betting rule fixed in advance loses. The biggest missing ingredient is
team news: the model trails the market most when the price moves late.

[Code and reports on GitHub]({REPO}) · [decision log]({DOCS}/decisions.md)
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="Football model vs the betting market", page_icon="⚽", layout="wide"
    )
    nav = st.navigation(
        [
            st.Page(season_page, title="2026/27 season", icon="🏆", default=True),
            st.Page(market_page, title="Model vs market", icon="📈"),
            st.Page(about_page, title="How it was built", icon="🛠️"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()

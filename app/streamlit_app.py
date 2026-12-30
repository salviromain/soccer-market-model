"""Public dashboard: can a model beat the football betting market?

Reads the small summaries in app/exports/ and the weekly CSVs in reports/forward/.
Run locally: uv run --group app streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from base64 import b64encode
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

EXPORTS = Path(__file__).parent / "exports"
FORWARD = Path(__file__).resolve().parents[1] / "reports" / "forward"
REPO = "https://github.com/salviromain/soccer-market-model"
DOCS = f"{REPO}/blob/main/docs"

# Darker series colours for legibility against a white chart background.
BLUE, ORANGE, AQUA = "#2056B5", "#B44D14", "#087D70"
GREY = "#66778D"
LEAGUES = ["EPL", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]
FLAGS = dict(zip(LEAGUES, ("gb-eng", "es", "de", "it", "fr"), strict=True))


def flag_url(code: str) -> str:
    return f"https://flagcdn.com/w40/{code}.png"


@st.cache_data
def club_badges() -> dict[str, str]:
    return json.loads((EXPORTS / "club_badges.json").read_text())


LEAGUE_CODES = dict(zip(LEAGUES, ("E0", "SP1", "D1", "I1", "F1"), strict=True))
FORM_COLORS = {"W": "🟢", "D": "🟡", "L": "🔴"}


def form_history() -> pd.DataFrame:
    path = FORWARD / "form_results.csv"
    if not path.exists():
        return pd.DataFrame(columns=["div", "team", "date", "form"])
    results = pd.read_csv(path, parse_dates=["date"])
    home = results.rename(columns={"home_team": "team"}).assign(
        form=results["result"].map({"H": "W", "D": "D", "A": "L"})
    )
    away = results.rename(columns={"away_team": "team"}).assign(
        form=results["result"].map({"H": "L", "D": "D", "A": "W"})
    )
    columns = ["div", "team", "date", "form"]
    return pd.concat([home[columns], away[columns]], ignore_index=True).sort_values("date")


def form_lookup(history: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    earlier = history.loc[history["date"].lt(cutoff)]
    recent = earlier.groupby(["div", "team"], sort=False).tail(5)
    return (
        recent.groupby(["div", "team"], sort=False)["form"]
        .agg(lambda results: " ".join(FORM_COLORS[result] for result in results))
        .to_dict()
    )


STATUS_LABELS = {
    "cl": "Champions League",
    "clq": "Champions League qualifying",
    "el": "Europa League",
    "conf": "Conference League",
    "down": "Relegation",
    "playoff": "Relegation playoff",
}


@st.cache_data
def status_icons() -> dict[str, str]:
    assets = Path(__file__).parent / "assets"
    return {
        key: "data:image/png;base64," + b64encode((assets / f"{key}.png").read_bytes()).decode()
        for key in STATUS_LABELS
    }


def standings_bands(league: str, teams: int) -> dict[int, str]:
    direct = 3 if league == "Ligue 1" else 4
    bands = dict.fromkeys(range(1, direct + 1), "cl")
    if league == "Ligue 1":
        bands[4] = "clq"
    bands[5] = "el"
    if league != "EPL":
        bands[6] = "conf"

    has_playoff = league in {"Bundesliga", "Ligue 1"}
    bands.update(dict.fromkeys(range(teams - (1 if has_playoff else 2), teams + 1), "down"))
    if has_playoff:
        bands[teams - 2] = "playoff"
    return bands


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
        chart.configure_axis(
            gridColor="#E2E8F1",
            labelColor="#46566D",
            titleColor="#35465E",
            labelFontSize=12,
            titleFontSize=12,
            titlePadding=12,
        )
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None, labelColor="#191919", labelLimit=320)
    )


# ---------------------------------------------------------------- pages


def season_page() -> None:
    m = meta()
    st.title(f"{m['season']} season outlook")
    st.caption(
        f"Results up to {pd.Timestamp(m['results_up_to']):%d %B %Y}. The rest of each season "
        "is played 20,000 times with the xG Dixon-Coles model."
    )
    league = st.selectbox("League", LEAGUES)
    st.image(flag_url(FLAGS[league]), width=32)
    t = load("season")
    g = t[t["league"] == (league or "EPL")].sort_values(["exp_pts", "pts"], ascending=False)
    pct = g[["p_title", "p_top4", "p_bottom3"]] * 100  # table shows whole percentages
    cutoff = pd.Timestamp(m["results_up_to"]) + pd.Timedelta(days=1)
    form = form_lookup(form_history(), cutoff)
    bands = standings_bands(league, len(g))
    icons = status_icons()
    table = g.assign(
        projected_rank=range(1, len(g) + 1),
        badge=g["team"].map(club_badges()),
        form=g["team"].map(lambda team: form.get((LEAGUE_CODES[league], team), "—")),
        **{f"{c}_pct": pct[c] for c in pct},
    )
    table["status"] = table["projected_rank"].map(bands).map(icons)

    contenders = g[g["p_title"] >= 0.01].sort_values("p_title", ascending=False)
    leader = g.loc[g["p_title"].idxmax()]
    a, b, c = st.columns(3)
    a.metric("Title favourite", leader["team"], border=True)
    b.metric("Title chance", f"{leader['p_title']:.0%}", border=True)
    c.metric("Projected points", f"{leader['exp_pts']:.0f}", border=True)
    st.subheader("Title race")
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
            y=alt.Y("team:N", sort=contenders["team"].tolist(), title=None),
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

    st.subheader("Projected standings")
    st.caption(
        "Europe shows the standard league places for 2027/28. Cup results, European "
        "titleholders and bonus Champions League places can move the cutoffs."
    )
    if league == "EPL":
        st.caption(
            "England’s Conference League place goes via the EFL Cup and can pass to the league."
        )
    if league == "Serie A":
        st.caption("Serie A uses a relegation playoff if 17th and 18th finish level on points.")
    legend = " ".join(
        f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:14px">'
        f'<img src="{icons[key]}" width="18" height="18" alt=""> {label}</span>'
        for key, label in STATUS_LABELS.items()
        if key in bands.values()
    )
    st.html(f'<div style="display:flex;flex-wrap:wrap;gap:4px;font-size:.85rem">{legend}</div>')
    st.caption("Last five league results, oldest first · 🟢 Win · 🟡 Draw · 🔴 Loss")
    pcol = st.column_config.ProgressColumn
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=35 * len(g) + 38,
        column_order=["projected_rank", "badge", "team", "form", "status", "played", "pts", "gd",
                      "exp_pts", "p_title_pct", "p_top4_pct", "p_bottom3_pct"],
        column_config={
            "badge": st.column_config.ImageColumn(" ", width="small"),
            "team": "Team",
            "projected_rank": "Proj. rank",
            "form": "Last five",
            "status": st.column_config.ImageColumn("Status", width="small"),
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
        "Log-loss gap to close",
        f"{b['vs_close']:+.3f}",
        border=True,
        help="1X2 log loss, model minus market. 0 = as good as the market. Target: 0.01 to 0.02.",
    )
    c2.metric(
        "1X2 betting return",
        f"{model_1x2['roi']:+.1%}",
        border=True,
        help="Pre-registered rule, 1X2, best available price, quarter Kelly stakes.",
    )
    c3.metric("Final bankroll from $100", f"${100 * model_1x2['final_bankroll']:.2f}", border=True)

    st.subheader("Forecast accuracy")
    st.caption("1X2 log loss, lower is better. The market's closing odds are the bar to beat.")
    pivot = scores.pivot_table(index="forecaster", columns="group", values="log_loss", sort=False)
    st.dataframe(
        pivot[["Development", "Selection", "Test"]].rename_axis("Forecaster").reset_index(),
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in pivot.columns},
    )

    st.subheader("Probability calibration")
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
    st.altair_chart(_style((diag + curve).properties(height=340)), width="stretch")
    st.caption("Each dot groups similar forecasts. The dashed line shows perfect calibration.")

    st.subheader("Betting backtest")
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


def calibration_panel() -> None:
    with st.expander("Draw and home-win calibration experiment"):
        st.caption(
            "Each adjustment is compared with the baseline on the same new matches. "
            "The primary metric is 1X2 log loss. Lower is better."
        )
        path = FORWARD / "calibration_scores.csv"
        if not path.exists() or (scores := pd.read_csv(path)).empty:
            st.info("The comparison appears when fixtures recorded for this experiment settle.")
            return
        metrics = scores.assign(
            gap=scores["log_loss_adjusted"] - scores["log_loss_baseline"],
            outcome=scores["outcome"].map({"home": "Home win", "draw": "Draw"}),
        )
        names = {
            "outcome": "Outcome adjusted",
            "matches": "Matches",
            "multiplier": "Multiplier",
            "log_loss_baseline": "Baseline log loss",
            "log_loss_adjusted": "Adjusted log loss",
            "gap": "Log loss change",
            "gap_low": "95% interval low",
            "gap_high": "95% interval high",
        }
        st.dataframe(metrics[list(names)].rename(columns=names).round(5), hide_index=True)
        bins = pd.read_csv(FORWARD / "calibration_reliability.csv")
        labels = {"draw": "Draw", "home": "Home win"}
        outcome = st.selectbox("Reliability curve", ["draw", "home"], format_func=labels.get)
        bins = bins[bins["outcome"].eq(outcome)]
        if bins.empty:
            return
        axis = alt.Axis(format="%")
        diagonal = (
            alt.Chart(pd.DataFrame({"p": [0, 1]}))
            .mark_line(color=GREY, strokeDash=[4, 3])
            .encode(x="p:Q", y="p:Q")
        )
        curve = (
            alt.Chart(bins)
            .mark_line(point=True)
            .encode(
                x=alt.X("forecast:Q", title="Mean forecast probability", axis=axis),
                y=alt.Y("observed:Q", title="Observed frequency", axis=axis),
                color=alt.Color(
                    "variant:N",
                    scale=alt.Scale(domain=["Baseline", "Adjusted"], range=[BLUE, ORANGE]),
                ),
                tooltip=[
                    alt.Tooltip("variant:N", title="Forecast"),
                    alt.Tooltip("matches:Q", title="Matches"),
                    alt.Tooltip("forecast:Q", title="Mean forecast", format=".1%"),
                    alt.Tooltip("observed:Q", title="Observed", format=".1%"),
                ],
            )
        )
        st.altair_chart(_style((diagonal + curve).properties(height=280)), width="stretch")
        st.caption("Points use 10-percentage-point probability bands. Check the count per point.")


def hot_streak_panel() -> None:
    with st.expander("Hot-streak experiment"):
        st.caption(
            "The experiment boosts the win probability of a favourite with a baseline chance "
            "of 60% or more when its last five matches exceeded its expected xG difference "
            "by at least 0.50 per game. Lower log loss is better."
        )
        path = FORWARD / "hot_streak_scores.csv"
        scores = pd.read_csv(path) if path.exists() else pd.DataFrame()
        sides = {"all": "All favourites", "home": "Home favourites", "away": "Away favourites"}
        if "favourite_side" not in scores:
            scores["favourite_side"] = "all"
        for side, label in sides.items():
            if side != "all" and not scores["favourite_side"].eq(side).any():
                st.caption(f"{label} · 0 qualifying matches scored")
        if scores.empty:
            return
        columns = {
            "favourite_side": "Group",
            "matches": "Qualifying matches scored",
            "multiplier": "Win multiplier",
            "log_loss_baseline": "Baseline log loss",
            "log_loss_adjusted": "Adjusted log loss",
            "gap": "Log loss change",
            "gap_low": "95% interval low",
            "gap_high": "95% interval high",
        }
        scores = scores.assign(
            favourite_side=scores["favourite_side"].map(sides),
            gap=scores["log_loss_adjusted"] - scores["log_loss_baseline"],
        )
        st.dataframe(scores[list(columns)].rename(columns=columns).round(5), hide_index=True)


def lineup_panel() -> None:
    with st.expander("EPL confirmed-lineup experiment"):
        st.caption(
            "The lineup forecast adjusts the weekly Dixon–Coles scoring rates when both XIs "
            "are seen by 15 minutes before kickoff. Lower log loss is better."
        )
        folder = FORWARD.parent / "lineups"
        path = folder / "observations.jsonl"
        observations = (
            [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        )
        latest = {row["match_id"]: row for row in observations}
        count = sum(row["state"] == "forecast" for row in latest.values())
        st.caption(f"{len(latest)} EPL fixtures with both XIs captured · {count} paired forecasts")
        path = folder / "scores.csv"
        if not path.exists() or (scores := pd.read_csv(path)).empty:
            st.info("Paired log loss appears after the first lineup forecast settles.")
            return
        fields = {
            "market": "Market",
            "matches": "Matches scored",
            "log_loss_baseline": "Weekly baseline",
            "log_loss_lineup": "With lineups",
            "gap": "Log loss change",
            "gap_low": "95% interval low",
            "gap_high": "95% interval high",
        }
        scores["gap"] = scores["log_loss_lineup"] - scores["log_loss_baseline"]
        st.dataframe(scores[list(fields)].rename(columns=fields).round(5), hide_index=True)


@st.fragment(run_every="60s")
def forward_page() -> None:
    st.title("Weekly forward test")
    st.caption("Pre-kickoff Dixon–Coles forecasts for the Big Five leagues. All times are UTC.")
    forecast_path = FORWARD / "forecasts.csv"
    if not forecast_path.exists():
        st.info("The weekly job will publish the first forecast batch here.")
        return

    forecasts = pd.read_csv(forecast_path)
    scores = pd.read_csv(FORWARD / "scores.csv")
    if forecasts.empty:
        st.info("There are no recorded forecasts yet.")
        return

    forecasts["recorded"] = pd.to_datetime(forecasts["recorded_utc"], utc=True, format="mixed")
    forecasts["kickoff"] = pd.to_datetime(forecasts["kickoff_utc"], utc=True, format="mixed")
    forecasts["batch"] = forecasts["recorded"].dt.strftime("%Y-%m-%d")
    st.caption(f"Latest forecast recorded {forecasts['recorded'].max():%d %b %Y at %H:%M} UTC.")
    a, b = st.columns(2)
    a.metric("Forecasts recorded", f"{len(forecasts):,}", border=True)
    scored = scores.set_index("market")["matches"]
    b.metric("1X2 matches scored", f"{scored.get('1X2', 0):,}", border=True)
    st.subheader("Match forecasts")
    date_filter, league_filter = st.columns(2)
    batch = date_filter.selectbox(
        "Forecast date (UTC)",
        ["All dates", *sorted(forecasts["batch"].unique(), reverse=True)],
        index=1,
    )
    games = forecasts if batch == "All dates" else forecasts.loc[forecasts["batch"].eq(batch)]
    league_names = {code: name for name, code in LEAGUE_CODES.items()}
    games = games.assign(league=games["div"].map(league_names).fillna(games["div"]))
    league = league_filter.selectbox("League", ["All leagues", *sorted(games["league"].unique())])
    if league != "All leagues":
        games = games.loc[games["league"].eq(league)]

    result_path = FORWARD / "results.csv"
    if result_path.exists():
        results = pd.read_csv(result_path)
        results["score"] = (
            results["home_goals"].astype("Int64").astype("string")
            + "–"
            + results["away_goals"].astype("Int64").astype("string")
        )
        games = games.merge(results[["match_id", "score"]], on="match_id", how="left")
    else:
        games = games.assign(score=pd.NA)
    history = form_history()
    games["form_date"] = (
        games["recorded"].dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    )
    games = games.assign(home_form="—", away_form="—")
    for day, batch_games in games.groupby("form_date"):
        lookup = form_lookup(history, day)
        for side in ("home", "away"):
            games.loc[batch_games.index, f"{side}_form"] = [
                lookup.get((div, team), "—")
                for div, team in zip(batch_games["div"], batch_games[f"{side}_team"], strict=True)
            ]
    columns = {
        "flag": "Country",
        "home_badge": "Home badge",
        "home_team": "Home",
        "home_form": "Home last five",
        "away_badge": "Away badge",
        "away_team": "Away",
        "away_form": "Away last five",
        "score": "Final score",
        "p_home": "Home win",
        "p_draw": "Draw",
        "p_away": "Away win",
        "p_over": "Over 2.5",
        "p_under": "Under 2.5",
        "kickoff": "Listed kickoff (UTC)",
        "league": "League",
    }
    badges = club_badges()
    games = games.sort_values("kickoff").assign(
        flag=lambda g: g["league"].map({name: flag_url(code) for name, code in FLAGS.items()}),
        home_badge=lambda g: g["home_team"].map(badges),
        away_badge=lambda g: g["away_team"].map(badges),
        kickoff=lambda g: g["kickoff"].dt.strftime("%d %b %Y %H:%M"),
        score=lambda g: g["score"].fillna("Pending"),
    )
    st.dataframe(
        games[list(columns)].rename(columns=columns),
        hide_index=True,
        width="stretch",
        column_config={
            **{
                columns[c]: st.column_config.ImageColumn(" ", width="small")
                for c in ("flag", "home_badge", "away_badge")
            },
            **{
                columns[c]: st.column_config.NumberColumn(format="percent")
                for c in ("p_home", "p_draw", "p_away", "p_over", "p_under")
            },
        },
    )
    st.caption(
        "Last five league results before the forecast date, oldest first. "
        "🟢 Win · 🟡 Draw · 🔴 Loss. "
        "Final scores and market comparisons refresh after the weekly run."
    )
    st.subheader("Cumulative results")
    if scores.empty:
        st.info("Market comparisons appear once results and closing odds are available.")
    else:
        columns = {
            "market": "Market",
            "matches": "Matches scored",
            "log_loss_model": "Model log loss",
            "log_loss_market": "Closing-line log loss",
            "brier_model": "Model Brier",
            "brier_market": "Closing-line Brier",
            "rps_model": "Model RPS",
            "rps_market": "Closing-line RPS",
        }
        st.caption("Model and closing line are scored on the same matches. Lower is better.")
        st.dataframe(
            scores[list(columns)].rename(columns=columns).round(4),
            hide_index=True,
            width="stretch",
        )

    calibration_panel()
    hot_streak_panel()
    lineup_panel()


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
    st.sidebar.markdown("**Football Forecasts**")
    st.sidebar.caption("Big Five league analytics")
    nav = st.navigation(
        [
            st.Page(forward_page, title="Weekly forward test", default=True),
            st.Page(season_page, title="Season outlook"),
            st.Page(market_page, title="Model vs market"),
            st.Page(about_page, title="Methodology"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()

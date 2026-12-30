"""Replay pre-match 1X2 paper decisions from timestamped, outcome-level quote updates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from soccer_model.evaluation.devig import power
from soccer_model.replay.quotes import COLUMNS, OUTCOMES

PROB = ["p_home", "p_draw", "p_away"]


@dataclass(frozen=True)
class Replay:
    reference: str
    target: str
    mode: str
    horizon_minutes: int
    max_age_seconds: int
    latency_seconds: int
    fill_window_seconds: int
    min_edge: float
    commission: float
    stake: float
    bankroll: float
    currency: str
    require_size: bool
    archive_lag_seconds: int = 0

    def __post_init__(self):
        if self.reference == self.target or not (self.reference and self.target):
            raise ValueError("Use distinct reference and target venues")
        if self.mode not in {"archive", "observed"}:
            raise ValueError("Choose archive or observed mode")
        if (
            min(
                self.horizon_minutes,
                self.max_age_seconds,
                self.latency_seconds,
                self.fill_window_seconds,
                self.stake,
                self.bankroll,
            )
            <= 0
        ):
            raise ValueError("Horizon, timing and exposure settings must be positive")
        if not (0 <= self.commission < 1 and 0 <= self.min_edge < 1):
            raise ValueError("Invalid commission or edge")
        if self.archive_lag_seconds < 0 or not self.currency:
            raise ValueError("Invalid archive lag or currency")


def utc(values: pd.Series) -> pd.Series:
    """Reject timezone-naive input rather than guessing the venue's timezone."""
    present = values.dropna().astype(str)
    if not present.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError("Timestamps must carry an explicit offset")
    return pd.to_datetime(values, utc=True, format="mixed")


def prepare_quotes(quotes: pd.DataFrame, cfg: Replay) -> pd.DataFrame:
    quotes = quotes[COLUMNS].copy()
    keys = ["match_id", "venue", "outcome", "quote_id", "source_at", "active"]
    if quotes[keys].isna().any().any() or quotes["quote_id"].duplicated().any():
        raise ValueError("Quote keys must be complete and IDs unique")
    if not quotes["outcome"].isin(OUTCOMES).all() or not quotes["active"].isin([True, False]).all():
        raise ValueError("Invalid outcome or active flag")
    quotes[["match_id", "quote_id"]] = quotes[["match_id", "quote_id"]].astype(str)
    for field in ("source_at", "observed_at"):
        quotes[field] = utc(quotes[field])
    if quotes["observed_at"].lt(quotes["source_at"]).any():
        raise ValueError("Receipt time precedes source time")
    if cfg.mode == "observed":
        if quotes["observed_at"].isna().any():
            raise ValueError("Observed replay requires actual receipt timestamps")
        quotes["available_at"] = quotes["observed_at"]
    else:
        quotes["available_at"] = quotes["source_at"] + pd.Timedelta(seconds=cfg.archive_lag_seconds)
    tie = ["match_id", "venue", "outcome", "source_at"]
    if quotes.duplicated(tie).any():
        raise ValueError("Ambiguous same-time quote updates")
    for field in ("back", "lay", "available"):
        quotes[field] = pd.to_numeric(quotes[field], errors="raise").astype(float)
    # Ignore late-arriving older states for the same outcome.
    quotes = quotes.sort_values(["available_at", "source_at"])
    latest = quotes.groupby(["match_id", "venue", "outcome"])["source_at"].cummax()
    return quotes.loc[quotes["source_at"].eq(latest)]


def effective(odds, commission):
    return 1 + (odds - 1) * (1 - commission)


def board(updates: pd.DataFrame, at: pd.Timestamp, max_age: int) -> pd.DataFrame | None:
    current = updates.loc[updates["available_at"].le(at)].drop_duplicates("outcome", keep="last")
    if len(current) != 3:
        return None
    current = current.set_index("outcome").loc[list(OUTCOMES)]
    if (
        not current["active"].all()
        or not (np.isfinite(current["back"]) & current["back"].gt(1)).all()
        or at - current["source_at"].min() > pd.Timedelta(seconds=max_age)
    ):
        return None
    return current


def prepare_matches(fixtures: pd.DataFrame) -> pd.DataFrame:
    fixtures = fixtures.copy()
    for field in ("kickoff_at", "settled_at"):
        fixtures[field] = utc(fixtures[field])
    if (
        fixtures[["match_id", "kickoff_at"]].isna().any().any()
        or fixtures["match_id"].duplicated().any()
    ):
        raise ValueError("Expected unique fixtures and valid kickoffs")
    fixtures["match_id"] = fixtures["match_id"].astype(str)
    settled = fixtures["settled_at"].notna()
    if not settled.eq(fixtures["result"].notna()).all():
        raise ValueError("Provide settlement time and result together")
    if (
        fixtures.loc[settled, "settled_at"].le(fixtures.loc[settled, "kickoff_at"]).any()
        or not fixtures.loc[settled, "result"].isin([*OUTCOMES, "void"]).all()
    ):
        raise ValueError("Invalid settlement")
    return fixtures


def signal_rows(fixtures: pd.DataFrame, quotes: pd.DataFrame, cfg: Replay) -> pd.DataFrame:
    """One fixture row, including missed markets; quote IDs retain the as-of inputs."""
    rows = []
    for fixture in fixtures.itertuples(index=False):
        decision = fixture.kickoff_at - pd.Timedelta(minutes=cfg.horizon_minutes)
        market = quotes.loc[quotes["match_id"].eq(fixture.match_id)]
        reference = market.loc[market["venue"].eq(cfg.reference)]
        target = market.loc[market["venue"].eq(cfg.target)]
        ref_board = board(reference, decision, cfg.max_age_seconds)
        target_board = board(target, decision, cfg.max_age_seconds)
        row = {
            "match_id": fixture.match_id,
            "decision_at": decision,
            "kickoff_at": fixture.kickoff_at,
            "settled_at": fixture.settled_at,
            "result": fixture.result,
            "close_reference": cfg.reference,
        }
        if ref_board is not None:
            row.update(zip(PROB, power(ref_board["back"].to_numpy()[None, :])[0], strict=True))
            row["reference_quote_ids"] = "|".join(ref_board["quote_id"])
        if target_board is not None:
            row.update({f"target_{side}": target_board.loc[side, "back"] for side in OUTCOMES})
            row["target_quote_ids"] = "|".join(target_board["quote_id"])
        # A pre-kickoff comparison anchor; excluded from every selection and fill decision.
        close = board(
            reference, fixture.kickoff_at - pd.Timedelta(nanoseconds=1), cfg.max_age_seconds
        )
        if close is not None:
            row["close_quote_ids"] = "|".join(close["quote_id"])
            fair = power(close["back"].to_numpy()[None, :])[0]
            row.update({f"close_{s}": p for s, p in zip(OUTCOMES, fair, strict=True)})
        rows.append(row)
    columns = [
        "match_id",
        "decision_at",
        "kickoff_at",
        "settled_at",
        "result",
        "close_reference",
        *PROB,
        "reference_quote_ids",
        "target_quote_ids",
        "close_quote_ids",
        *(f"{prefix}_{s}" for prefix in ("target", "close") for s in OUTCOMES),
    ]
    return pd.DataFrame(rows, columns=columns)


def order(row, probabilities: np.ndarray, updates: pd.DataFrame, cfg: Replay) -> dict:
    if pd.isna(row.reference_quote_ids):
        return {"status": "missing_or_stale_reference"}
    if pd.isna(row.target_quote_ids):
        return {"status": "missing_or_stale_target"}
    if not np.isfinite(probabilities).all():
        return {"status": "missing_policy_forecast"}
    prices = np.array([getattr(row, f"target_{s}") for s in OUTCOMES])
    edges = probabilities * effective(prices, cfg.commission) - 1
    i = int(edges.argmax())
    if edges[i] < cfg.min_edge:
        return {"status": "below_edge"}
    side = OUTCOMES[i]
    sent = row.decision_at + pd.Timedelta(seconds=cfg.latency_seconds)
    deadline = min(sent + pd.Timedelta(seconds=cfg.fill_window_seconds), row.kickoff_at)
    window = updates.loc[
        updates["outcome"].eq(side)
        & updates["available_at"].ge(sent)
        & updates["available_at"].lt(deadline)
    ]
    candidate = {"outcome": side, "decision_price": prices[i], "decision_edge": edges[i]}
    if window.empty:
        return candidate | {"status": "no_post_delay_update"}
    quote = window.iloc[0]
    candidate["fill_quote_id"] = quote["quote_id"]
    if not quote["active"]:
        return candidate | {"status": "inactive_after_delay"}
    if (
        not np.isfinite(quote["back"])
        or quote["back"] <= 1
        or quote["available_at"] - quote["source_at"] > pd.Timedelta(seconds=cfg.max_age_seconds)
    ):
        return candidate | {"status": "invalid_or_stale_after_delay"}
    if probabilities[i] * effective(quote["back"], cfg.commission) - 1 < cfg.min_edge:
        return candidate | {"status": "price_moved"}
    known = (
        pd.notna(quote["available"])
        and np.isfinite(quote["available"])
        and pd.notna(quote["currency"])
        and quote["currency"] == cfg.currency
    )
    if (known and quote["available"] < cfg.stake) or (cfg.require_size and not known):
        return candidate | {"status": "insufficient_or_unverified_size"}
    return candidate | {
        "status": "paper_depth" if known else "paper_indicative",
        "fill_at": quote["available_at"],
        "fill_price": quote["back"],
        "net_price": effective(quote["back"], cfg.commission),
        "fill_lay": quote["lay"],
        "visible_size": quote["available"] if known else np.nan,
    }


def simulate(
    signals: pd.DataFrame, quotes: pd.DataFrame, cfg: Replay, probabilities: np.ndarray
) -> pd.DataFrame:
    """One paper position per fixture, with unsettled stakes reserved in fill-time order."""
    target = quotes.loc[quotes["venue"].eq(cfg.target)]
    orders = [
        order(row, probs, target.loc[target["match_id"].eq(row.match_id)], cfg)
        for row, probs in zip(signals.itertuples(index=False), probabilities, strict=True)
    ]
    audit = signals.join(pd.DataFrame(orders, index=signals.index))
    if "fill_at" not in audit:
        return audit
    cash, pending = cfg.bankroll, []
    for idx, row in (
        audit.dropna(subset=["fill_at"]).sort_values(["fill_at", "match_id"]).iterrows()
    ):
        cash += sum(payout for time, payout in pending if pd.notna(time) and time <= row["fill_at"])
        pending = [
            (time, payout) for time, payout in pending if pd.isna(time) or time > row["fill_at"]
        ]
        if cash < cfg.stake:
            audit.loc[idx, "status"] = "insufficient_cash"
            continue
        cash -= cfg.stake
        audit.loc[idx, "stake"] = cfg.stake
        audit.loc[idx, "net_clv"] = row["net_price"] * row[f"close_{row['outcome']}"] - 1
        if pd.isna(row["settled_at"]):
            pending.append((pd.NaT, 0.0))
            continue
        payout = cfg.stake * (
            1
            if row["result"] == "void"
            else row["net_price"]
            if row["result"] == row["outcome"]
            else 0
        )
        audit.loc[idx, "profit"] = payout - cfg.stake
        pending.append((row["settled_at"], payout))
    return audit

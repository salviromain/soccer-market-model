import json
from dataclasses import asdict, replace

import pandas as pd
import pytest

from soccer_model.replay import evaluate
from soccer_model.replay.engine import (
    PROB,
    Replay,
    prepare_matches,
    prepare_quotes,
    signal_rows,
    simulate,
)
from soccer_model.replay.quotes import COLUMNS, history_updates


@pytest.fixture
def replay_inputs():
    cfg = Replay("sharp", "target", "observed", 90, 120, 5, 40, 0.02, 0.05, 1, 1, "EUR", False)
    kickoff = pd.Timestamp("2026-12-06T16:00Z")
    cut = kickoff - pd.Timedelta(minutes=90)
    fixtures = pd.DataFrame(
        [
            {
                "match_id": match,
                "kickoff_at": kickoff.isoformat(),
                "settled_at": (kickoff + pd.Timedelta(hours=2)).isoformat(),
                "result": "H",
            }
            for match in ("a", "b", "c", "d")
        ]
    )
    rows = []

    def tick(match, venue, side, price, source, observed=None, active=True):
        rows.append(
            dict(
                zip(
                    COLUMNS,
                    (
                        str(len(rows)),
                        match,
                        venue,
                        side,
                        source.isoformat(),
                        (observed if observed is not None else source).isoformat(),
                        active,
                        price,
                        None,
                        None,
                        None,
                    ),
                    strict=True,
                )
            )
        )

    for match in fixtures["match_id"]:
        for venue, prices in (("sharp", (2.0, 3.5, 4.5)), ("target", (2.5, 3.0, 3.2))):
            for side, price in zip("HDA", prices, strict=True):
                tick(match, venue, side, price, cut - pd.Timedelta(seconds=10))
        for side, price in zip("HDA", (1.9, 3.5, 4.5), strict=True):
            tick(match, "sharp", side, price, kickoff - pd.Timedelta(seconds=30))
        # This quote exists upstream before the decision but arrives too late to influence it.
        tick(
            match, "target", "H", 4.0, cut - pd.Timedelta(seconds=1), cut + pd.Timedelta(seconds=1)
        )
    for match in ("a", "b"):
        tick(match, "target", "H", 2.4, cut + pd.Timedelta(seconds=8))
    tick("c", "target", "H", 1.6, cut + pd.Timedelta(seconds=8))
    tick("c", "target", "H", 2.5, cut + pd.Timedelta(seconds=15))
    tick("d", "target", "H", 2.5, cut + pd.Timedelta(seconds=8), active=False)
    return cfg, fixtures, pd.DataFrame(rows)


def test_observed_replay_enforces_delay_limit_and_reserved_stakes(replay_inputs):
    cfg, fixtures, quotes = replay_inputs
    quotes = prepare_quotes(quotes, cfg)
    signals = signal_rows(prepare_matches(fixtures), quotes, cfg)
    audit = simulate(signals, quotes, cfg, signals[PROB].to_numpy()).set_index("match_id")
    assert audit["status"].to_dict() == {
        "a": "paper_indicative",
        "b": "insufficient_cash",
        "c": "price_moved",
        "d": "inactive_after_delay",
    }
    assert audit.loc["a", "decision_price"] == 2.5
    assert audit.loc["a", "fill_price"] == 2.4
    assert audit.loc["a", "profit"] == pytest.approx(1.33)
    required = simulate(signals, quotes, replace(cfg, require_size=True), signals[PROB].to_numpy())
    assert required.loc[0, "status"] == "insufficient_or_unverified_size"


def test_archive_preserves_suspensions_and_never_invents_receipt_time():
    updates = [
        {
            "createdAt": "2026-12-06T14:15:00Z",
            "active": True,
            "price": 2.3,
            "limit": 100,
            "exchangeMeta": None,
        },
        {"createdAt": "2026-12-06T14:40:00Z", "active": False, "price": 2.3},
    ]
    payload = {
        "fixtureId": "foo",
        "bookmakers": {
            "book": {"markets": {"101": {"outcomes": {"101": {"players": {"0": updates}}}}}}
        },
    }
    frame = history_updates(payload, "test")
    assert frame["active"].tolist() == [True, False]
    assert frame["observed_at"].isna().all()
    assert frame["available"].isna().all()


def test_replay_cli_writes_audit_and_summary(replay_inputs, tmp_path, monkeypatch):
    cfg, fixtures, quotes = replay_inputs
    fixtures.to_csv(tmp_path / "fixtures.csv", index=False)
    quotes.to_csv(tmp_path / "quotes.csv", index=False)
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    monkeypatch.setattr(
        "sys.argv",
        [
            "replay",
            "--fixtures",
            str(tmp_path / "fixtures.csv"),
            "--quotes",
            str(tmp_path / "quotes.csv"),
            "--config",
            str(tmp_path / "config.json"),
            "--out",
            str(tmp_path / "report"),
        ],
    )
    evaluate.main()
    manifest = json.loads((tmp_path / "report/report.json").read_text())
    assert manifest["metrics"]["raw"]["fills"] == 1
    assert manifest["metrics"]["raw"]["net_profit"] == pytest.approx(1.33)
    assert (tmp_path / "report/raw.csv").exists()
    with pytest.raises(SystemExit):
        evaluate.main()


def test_calibration_uses_only_settled_training_matches_and_asof_forecasts():
    start = pd.Timestamp("2026-08-02T16:00Z")
    dates = pd.date_range(start, periods=17, freq="7D")
    signals = pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(len(dates))],
            "decision_at": dates,
            "kickoff_at": dates + pd.Timedelta(minutes=90),
            "settled_at": dates + pd.Timedelta(hours=4),
            "result": (["H", "D", "A"] * 6)[:17],
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.2,
        }
    )
    forecasts = signals[["match_id", *PROB]].assign(
        recorded_utc=dates - pd.Timedelta(minutes=10),
        model="dc_xg_v1",
        revision="rev",
        fixture_sha256="hash",
    )
    split = dates[8]
    signals.loc[7, "settled_at"] = split + pd.Timedelta(seconds=1)
    forecasts.loc[16, "recorded_utc"] = dates[-1] + pd.Timedelta(seconds=1)
    _, policies, metrics = evaluate.compare(signals, forecasts, split, penalty=0.1)
    assert metrics["fit_fixtures"] == 7
    assert metrics["paired_forecast_fixtures"] == 8
    for values in policies.values():
        assert pd.isna(values[-1]).all()
        assert sum(values[0]) == pytest.approx(1)
    assert metrics["football_minus_market_intervals"]["1"] is not None

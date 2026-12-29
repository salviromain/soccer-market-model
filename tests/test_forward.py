import pandas as pd
import pytest

from soccer_model.forward import ledger


def test_upcoming_converts_british_summer_time_and_skips_started_matches():
    csv = (
        b"Div,Date,Time,HomeTeam,AwayTeam\n"
        b"E0,22/08/2026,14:00,Hull,Arsenal\n"
        b"E0,22/08/2026,15:00,Coventry,Leeds\n"
    )
    forecasts = ledger.upcoming(csv, "2627", pd.Timestamp("2026-08-22T13:00:00Z"))
    assert forecasts["match_id"].tolist() == ["E0-2627-coventry-leeds"]
    assert forecasts["kickoff_utc"].iloc[0] == pd.Timestamp("2026-08-22T14:00:00Z")


def test_evaluation_rejects_forecast_made_after_rescheduled_kickoff(monkeypatch):
    matches = pd.DataFrame(
        {
            "match_id": ["late", "valid"],
            "time_uk": ["15:00", "15:00"],
            "home_goals": [3, 3],
            "away_goals": [0, 0],
        }
    )
    common = dict(zip(ledger.P12 + ledger.POU, [0.5, 0.25, 0.25, 0.5, 0.5], strict=True))
    probabilities = pd.DataFrame(
        [
            {
                "match_id": "late",
                "kickoff_utc": "2026-08-23T14:00:00Z",
                "recorded_utc": "2026-08-22T14:30:00Z",
                **common,
            },
            {
                "match_id": "valid",
                "kickoff_utc": "2026-08-22T14:00:00Z",
                "recorded_utc": "2026-08-22T13:30:00Z",
                **common,
            },
        ]
    )
    results = matches[["match_id"]].assign(
        date=pd.Timestamp("2026-08-22"),
        result="H",
        over_2_5=True,
        source_1x2="betfair",
        source_ou=None,
        **common,
    )
    monkeypatch.setattr(ledger, "build", lambda _: results)
    scores = ledger.evaluate(probabilities, matches)
    assert scores["matches"].tolist() == [1]
    assert scores["log_loss_model"].iloc[0] == pytest.approx(scores["log_loss_market"].iloc[0])

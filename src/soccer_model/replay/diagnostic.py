"""Score calibrated Football-Data prices as a coarse diagnostic, without replaying fills."""

from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation.compare import pre_closing
from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.forward.ledger import P12, POU
from soccer_model.models.walk_forward import DEV_SEASONS, SELECTION_SEASONS
from soccer_model.replay.evaluate import block_interval, combine, fit_policy

DATA = Path("data/processed")


def main() -> None:
    matches = pd.read_parquet(DATA / "matches.parquet").set_index("match_id")
    blend = pd.read_parquet(DATA / "predictions_blend.parquet").set_index("match_id")
    fixtures = matches.loc[blend.index]
    prices = pre_closing(fixtures)
    for name, columns in (("1X2", P12), ("O/U 2.5", POU)):
        valid = prices[columns].notna().all(axis=1) & blend[columns].notna().all(axis=1)
        train = valid & fixtures["season"].isin(DEV_SEASONS)
        test = valid & fixtures["season"].isin(SELECTION_SEASONS)
        actual = (
            result_index(fixtures["result"])
            if name == "1X2"
            else np.where(fixtures["home_goals"] + fixtures["away_goals"] > 2, 0, 1)
        )
        market = prices.loc[test, columns].to_numpy()
        football = blend.loc[test, columns].to_numpy()
        log_market = np.log(market)
        disagreement = np.log(football) - log_market
        scores = {"raw": log_loss(market, actual[test])}
        for label, use_football in (("market", False), ("football", True)):
            coeff = fit_policy(
                prices.loc[train, columns].to_numpy(),
                blend.loc[train, columns].to_numpy(),
                actual[train],
                use_football,
                0.1,
            )
            scores[label] = log_loss(combine(log_market, disagreement, coeff), actual[test])
        difference = scores["football"] - scores["market"]
        dates = pd.to_datetime(fixtures.loc[test, "date"], utc=True)
        print(
            name,
            f"{train.sum()} fitting / {test.sum()} scoring",
            {label: round(loss.mean(), 6) for label, loss in scores.items()},
        )
        print("Football minus calibrated market:", difference.mean())
        print(
            "1-week and 2-week intervals:",
            *(
                block_interval(dates, difference, np.ones(len(difference)), weeks)
                for weeks in (1, 2)
            ),
        )


if __name__ == "__main__":
    main()

import pytest

from soccer_model.evaluation import test_set


def test_predict_refuses_to_reopen_the_test(tmp_path, monkeypatch):
    paths = {k: tmp_path / f"{k}.parquet" for k in test_set.PATHS}
    paths["blend"].write_text("already opened")
    monkeypatch.setattr(test_set, "PATHS", paths)
    with pytest.raises(FileExistsError, match="opened once"):
        test_set.predict()


def test_settings_are_the_ones_chosen_before_the_test():
    assert test_set.XG_CONFIG.xg_weight == 0.5
    assert test_set.XG_CONFIG.xg_column == "xg"
    assert test_set.XG_CONFIG.half_life_days == 450.0
    assert test_set.BLEND_WEIGHT_XGB == 0.5

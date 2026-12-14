import pandas as pd
import pytest

from soccer_model.ingest import european as e

PAGE = """
{{#invoke:Football box|main
|date       = {{Start date|2025|9|16|df=y}}
|time       = 18:45
|team1      = [[Athletic Bilbao]] {{#invoke:flag|fbaicon|ESP}}
|score      = 0–2
|team2      = {{#invoke:flag|fbaicon|ENG}} [[Arsenal F.C.|Arsenal]]
|stadium    = [[San Mamés Stadium (2013)|San Mamés]], [[Bilbao]]
}}
{{Football box
|date       = {{Start date|2025|3|13|df=y}}
|time       = 18:45
|team1      = Lazio {{fbaicon|ITA}}
|score      = 1–1
|team2      = {{fbaicon|CZE}} Viktoria Plzeň
|stadium    = [[Stadio Olimpico]], [[Rome]]
}}
{{Football box
|date       = {{Start date|2026|12|9|df=y}}
|team1      = [[Chelsea F.C.|Chelsea]] {{fbaicon|ENG}}
|score      = [[#Match 1|Match 1]]
|team2      = {{fbaicon|ITA}} [[Inter Milan]]
}}
"""


def test_parse_wiki_reads_linked_and_plain_names_and_skips_unplayed():
    df = e.parse_wiki(PAGE, "UEFA Champions League")
    got = sorted(zip(df["date"].dt.strftime("%Y-%m-%d"), df["div"], df["name"], strict=True))
    assert got == [
        ("2025-03-13", "I1", "Lazio"),  # return leg: name not linked
        ("2025-09-16", "E0", "Arsenal F.C."),
        ("2025-09-16", "SP1", "Athletic Bilbao"),
    ]  # Plzeň is not big 5; Chelsea v Inter has no score yet


def test_parse_fbref_handles_name_order():
    df = pd.DataFrame(
        {
            "Competition_Name": ["UEFA Europa Conference League"],
            "Date": ["2023-04-13"],
            "Home": ["West Ham eng"],
            "Away": ["be Gent"],
            "HomeGoals": [4.0],
        }
    )
    out = e.parse_fbref(df)
    assert out[["div", "name", "competition"]].to_numpy().tolist() == [
        ["E0", "West Ham", "UEFA Conference League"]
    ]


def test_titles_include_finals():
    titles = e.wiki_titles(2024)
    assert "2024–25 UEFA Europa League knockout phase" in titles
    assert "2025 UEFA Europa League final" in titles
    assert len(titles) == 12
    old = e.wiki_titles(2022)  # before 2024/25: qualifying rounds only
    assert old == [
        "2022\u201323 UEFA Champions League qualifying phase and play-off round",
        "2022\u201323 UEFA Europa League qualifying phase and play-off round",
        "2022\u201323 UEFA Europa Conference League qualifying phase and play-off round",
    ]


def _raw():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-10-03", "2024-10-03", "2024-10-03", "1999-10-03"]),
            "div": "E0",
            "name": ["Arsenal", "Arsenal", "Arsenal F.C.", "Arsenal"],
            "competition": "UEFA Champions League",
            "source": ["fbref", "fbref", "wikipedia", "fbref"],
            "phase": "main",
            "season": ["2324", "2425", "2425", "9900"],
        }
    )


NAMES = pd.DataFrame(
    {
        "source": ["fbref", "wikipedia"],
        "div": ["E0", "E0"],
        "name": ["Arsenal", "Arsenal F.C."],
        "team": ["Arsenal", "Arsenal"],
    }
)


def test_one_source_per_season_and_no_1990s():
    out = e.european_matches(_raw(), NAMES)
    got = out[["season", "source"]].to_numpy().tolist()
    assert got == [["2324", "fbref"], ["2425", "wikipedia"]]


def test_unmapped_name_raises():
    names = NAMES.iloc[:1]
    with pytest.raises(ValueError, match="without a mapping"):
        e.european_matches(_raw(), names)


def test_overlap_check():
    assert e.compare_overlap(_raw(), NAMES) == {"both": 1, "fbref_only": 0, "wikipedia_only": 0}


def test_linked_subpages_follows_main_links_not_labels():
    text = (
        "{{Main|1=2019\u201320 UEFA Europa League qualifying (third and play-off round "
        "matches)#Main Path matches|l1=2019\u201320 UEFA Europa League second qualifying "
        "round matches}} {{Main|2018\u201319 UEFA Europa League qualifying}}"
    )
    assert e.linked_subpages(text, 2019) == [
        "2019\u201320 UEFA Europa League qualifying (third and play-off round matches)"
    ]

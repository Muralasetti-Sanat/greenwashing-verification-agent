import pandas as pd
import pytest

from greenwashing.demo import demo_registry
from greenwashing.scoring import gsi
from greenwashing.tools import Registry
from scripts.prepare_data import clean_ets


@pytest.fixture(scope="module")
def demo():
    return demo_registry()


@pytest.fixture(scope="module")
def real():
    return Registry.load()


def test_name_matching_ignores_legal_suffix(demo):
    assert demo.lookup_company("Northvale Power")[0] == ("Northvale Power PLC",
                                                         1.0)


def test_short_names_do_not_match_by_accident(real):
    assert real.lookup_company("Nestle") == [] or all(
        "Neste" not in m[0] for m in real.lookup_company("Nestle"))
    assert real.lookup_company("Neste")[0][0] == "Neste Oyj"


def test_unknown_company_returns_nothing(demo):
    assert demo.lookup_company("Tessarine Retail Holdings") == []
    assert demo.get_emissions("Tessarine Retail Holdings")["found"] is False


def test_small_coverage_gives_a_warning(demo):
    assert demo.get_emissions("Halcyon Foods GmbH")["coverage_warning"]
    assert demo.get_emissions("Northvale Power PLC")["coverage_warning"] is None


def test_facilities_add_up(demo):
    by_year = demo.get_emissions("Braedon Utilities NV")["by_year"]
    assert by_year[2024] == pytest.approx(33_600_000)


def test_ets_series_and_excluded_year(real):
    germany = real.get_sector_context("DE")
    assert germany["by_year"][2024] == 272_950_271
    assert germany["change_pct"] == -42.5
    assert real.get_sector_context("DE", 2025)["found"] is False
    assert real.get_sector_context("DE", 2023)["change_pct"] is None


def test_ets_cleaning_removes_nested_subtotals():
    rows = [("2. Verified emissions", "20-99", 100),
            ("2. Verified emissions", "20", 60),
            ("2. Verified emissions", "21-99", 40),
            ("2.1 Part of verified", "20-99", 70)]
    raw = pd.DataFrame([dict(country_code="DE", year=2023, value=v,
                             unit="tonne of CO2 equ.", citl_information=info,
                             main_activity_code=code)
                        for info, code, v in rows])
    assert clean_ets(raw)["value"].sum() == 100


def test_index():
    assert gsi(0.85, "NOT_TESTABLE") == 0.7
    assert gsi(0.85, "CONTRADICTED") == 0.94
    assert gsi(0.85, "PARSE_ERROR") is None

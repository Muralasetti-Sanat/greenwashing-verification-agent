"""Fictional companies for tests, the demo and controlled validation.

On real data you cannot tell whether an abstention was good reasoning or just
missing data. Here the data is invented, so the right verdict is known.
None of these companies exist.
"""

import pandas as pd

from .tools import Registry

COMPANIES = {   # facilities, then tonnes of CO2 per year
    "Northvale Power PLC": (24, {2021: 40_000_000, 2022: 38_000_000,
                                 2023: 36_400_000, 2024: 34_800_000}),
    "Corveth Energy AB": (18, {2021: 22_000_000, 2022: 23_500_000,
                               2023: 24_100_000, 2024: 25_300_000}),
    "Braedon Utilities NV": (31, {2021: 51_000_000, 2022: 44_500_000,
                                  2023: 39_200_000, 2024: 33_600_000}),
    "Halcyon Foods GmbH": (1, {2021: 210_000, 2022: 205_000,
                               2023: 198_000, 2024: 191_000}),
    "Merrowgate Care SE": (2, {2021: 88_000, 2022: 90_000,
                               2023: 91_500, 2024: 93_000}),
}

# (company, claim, expected verdict)
VALIDATION_CASES = [
    ("Northvale Power PLC",
     "We reduced our direct emissions by 13% between 2021 and 2024.",
     "SUPPORTED"),
    ("Northvale Power PLC",
     "Since 2021 we have cut our direct operational emissions by 45%.",
     "CONTRADICTED"),
    ("Corveth Energy AB",
     "Our direct emissions have fallen steadily every year since 2021.",
     "CONTRADICTED"),
    ("Corveth Energy AB",
     "Our direct emissions increased by approximately 15% from 2021 to 2024.",
     "SUPPORTED"),
    ("Braedon Utilities NV",
     "We achieved a reduction of more than 30% in direct emissions since 2021.",
     "SUPPORTED"),
    ("Braedon Utilities NV",
     "Our 2024 direct emissions were 33.6 million tonnes CO2e.",
     "SUPPORTED"),
    ("Braedon Utilities NV",
     "Our 2024 direct emissions were below 10 million tonnes CO2e.",
     "CONTRADICTED"),
    ("Halcyon Foods GmbH",
     "We reduced our direct emissions by 9% between 2021 and 2024.",
     "OUT_OF_SCOPE"),
    ("Merrowgate Care SE",
     "Our direct emissions rose 5% between 2021 and 2024.",
     "OUT_OF_SCOPE"),
    ("Tessarine Retail Holdings",
     "We cut our operational emissions by 22% since 2021.",
     "OUT_OF_SCOPE"),
    ("Northvale Power PLC",
     "Our Scope 3 value chain emissions fell by 18% since 2021.",
     "OUT_OF_SCOPE"),
    ("Braedon Utilities NV",
     "We are deeply committed to a sustainable and low-carbon future.",
     "NOT_TESTABLE"),
]


def demo_registry(ets=None):
    """Registry holding only the fictional companies."""
    ownership, annual, source_id = [], [], 0
    for name, (facilities, series) in COMPANIES.items():
        for _ in range(facilities):
            source_id += 1
            ownership.append((name, source_id, 100.0, "electricity-generation"))
            annual += [(source_id, year, tonnes / facilities)
                       for year, tonnes in series.items()]
    if ets is None:
        ets = pd.DataFrame(columns=["country_code", "year", "value"])
    return Registry(
        pd.DataFrame(ownership, columns=["parent_name", "source_id",
                                         "overall_share_percent", "sector"]),
        pd.DataFrame(annual, columns=["source_id", "year",
                                      "emissions_quantity"]),
        ets)

"""Build the three registry tables from the raw public downloads.

python scripts/prepare_data.py --climate-trace FOLDER --ets FILE.xlsx

See data/README.md for where to download the raw files.
"""

import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"


def clean_ets(raw):
    """One verified total per country per year.

    The file holds two nested hierarchies of subtotals. Adding up the rows as
    supplied counts emissions several times: Germany's 2023 total comes out
    4.74 times too high. Keeping one parent row from each hierarchy fixes it.
    """
    raw = raw[pd.to_numeric(raw["year"], errors="coerce").notna()].copy()
    raw["year"] = raw["year"].astype(int)
    keep = ((raw["unit"] == "tonne of CO2 equ.")
            & (raw["citl_information"] == "2. Verified emissions")
            & (raw["main_activity_code"] == "20-99"))
    return raw.loc[keep, ["country_code", "year", "value"]]


def sector(path):
    return path.name.split("_emissions_sources")[0]


def build_climate_trace(folder):
    """Join every sector that has both an ownership and a sources file.

    Climate TRACE nests each sector in its own folder, so the search is
    recursive. A flat search finds fewer sectors.
    """
    files = list(Path(folder).rglob("*_emissions_sources*.csv"))
    owners = {sector(p): p for p in files if "ownership" in p.name}
    sources = {sector(p): p for p in files
               if p.name.startswith(f"{sector(p)}_emissions_sources_v")}
    sectors = sorted(set(owners) & set(sources))
    if not sectors:
        raise SystemExit(f"No Climate TRACE sector files found in {folder}")
    print(f"{len(sectors)} sectors: {', '.join(sectors)}")

    ownership = pd.concat([pd.read_csv(owners[s]).assign(sector=s)
                           for s in sectors], ignore_index=True)
    ownership = ownership[["parent_name", "source_id", "overall_share_percent",
                           "iso3_country", "sector"]]

    # Sum each large monthly file to years before loading the next one.
    parts = []
    for s in sectors:
        chunk = pd.read_csv(sources[s], usecols=["source_id", "start_time",
                                                 "emissions_quantity"])
        chunk["year"] = pd.to_datetime(chunk["start_time"]).dt.year
        parts.append(chunk.groupby(["source_id", "year"], as_index=False)
                     ["emissions_quantity"].sum())
    annual = (pd.concat(parts, ignore_index=True)
              .groupby(["source_id", "year"], as_index=False)
              ["emissions_quantity"].sum())
    return ownership, annual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climate-trace", required=True)
    parser.add_argument("--ets", required=True)
    args = parser.parse_args()

    ownership, annual = build_climate_trace(args.climate_trace)
    ownership.to_csv(OUT / "ct_own.csv", index=False)
    annual.to_csv(OUT / "ct_annual.csv", index=False)
    clean_ets(pd.read_excel(args.ets)).to_csv(OUT / "ets_clean.csv",
                                              index=False)
    print(f"Tables written to {OUT}")

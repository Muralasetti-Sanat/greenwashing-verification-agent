"""The three verification tools, over two independent emissions registries.

Climate TRACE  facility-level emissions, linked to parent companies
EU ETS         verified national totals for stationary installations

Every limit of the data is returned with the data, so the agent sees it.
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Later years are incomplete in the releases used.
CT_LAST_COMPLETE_YEAR = 2025
ETS_LAST_COMPLETE_YEAR = 2024

LEGAL_SUFFIXES = (
    r"\b(ag|se|nv|bv|plc|ltd|limited|inc|corp|corporation|gmbh|co|kg|kgaa|"
    r"sa|spa|as|asa|oyj|ab|group|holding|holdings|company|the)\b"
)
ALIASES = {"e onse": "e on"}  # one source file drops the space in 'E.ON SE'


def normalise(name):
    """Lower-case, strip punctuation and legal suffixes."""
    text = re.sub(r"[^\w\s]", " ", str(name).lower())
    text = " ".join(re.sub(LEGAL_SUFFIXES, " ", text).split())
    return ALIASES.get(text, text)


class Registry:
    """Emissions tables plus the three tools the agent can call."""

    def __init__(self, ownership, annual, ets):
        self.ownership = ownership
        self.annual = annual
        self.ets = ets
        self._names = {p: normalise(p)
                       for p in ownership["parent_name"].dropna().unique()}

    @classmethod
    def load(cls, folder=DATA_DIR):
        """Load the real registries written by scripts/prepare_data.py."""
        folder = Path(folder)
        return cls(pd.read_csv(folder / "ct_own.csv"),
                   pd.read_csv(folder / "ct_annual.csv"),
                   pd.read_csv(folder / "ets_clean.csv"))

    # -- tool 1 ---------------------------------------------------------------
    def lookup_company(self, name, threshold=0.88, limit=5):
        """Match a company name to Climate TRACE parent companies.

        A false match is worse than no match, because it gives a confident
        wrong answer. Short names must therefore match almost exactly. This
        is what stops 'Nestle' matching 'Neste Oyj'.
        """
        query = normalise(name)
        if len(query) < 3:
            return []
        query_words = set(query.split())
        matches = []
        for parent, candidate in self._names.items():
            if len(candidate) < 3:
                continue
            words = set(candidate.split())
            contained = query_words <= words or words <= query_words
            if query == candidate:
                score = 1.0
            elif (contained and len(query_words) >= 2
                  and min(map(len, query_words | words)) >= 4):
                score = 0.95
            else:
                score = SequenceMatcher(None, query, candidate).ratio()
                if max(len(query), len(candidate)) <= 8 and score < 0.95:
                    score = 0.0
            if score >= threshold:
                matches.append((parent, round(score, 3)))
        return sorted(matches, key=lambda m: -m[1])[:limit]

    # -- tool 2 ---------------------------------------------------------------
    def get_emissions(self, parent_name, year=None):
        """Scope 1 emissions from owned facilities, weighted by ownership."""
        own = self.ownership[self.ownership["parent_name"] == parent_name]
        if own.empty:
            return {"found": False, "company": parent_name}

        rows = own.merge(self.annual, on="source_id", how="left")
        if year:
            rows = rows[rows["year"] == year]
        share = own["overall_share_percent"].fillna(100) / 100
        share_by_source = dict(zip(own["source_id"], share))
        rows = rows.assign(
            attributed=rows["emissions_quantity"]
            * rows["source_id"].map(share_by_source).fillna(1.0))

        by_year = {int(k): round(float(v), 0)
                   for k, v in rows.groupby("year")["attributed"].sum().items()}
        complete = {k: v for k, v in by_year.items()
                    if k <= CT_LAST_COMPLETE_YEAR}
        partial = {k: v for k, v in by_year.items()
                   if k > CT_LAST_COMPLETE_YEAR}
        facilities = int(own["source_id"].nunique())

        if facilities <= 2:
            warning = ("Very limited: single facility only. Not representative "
                       "of corporate-level emissions.")
        elif facilities < 10:
            warning = "Partial: covers listed sectors only."
        else:
            warning = None

        return {
            "found": True,
            "company": parent_name,
            "facilities": facilities,
            "sectors_covered": sorted(own["sector"].dropna().unique().tolist()),
            "total_tonnes_co2": round(sum(complete.values()), 0),
            "by_year": complete,
            "partial_years": partial,
            "years_covered": (f"{min(complete)}-{max(complete)}"
                              if complete else None),
            "ownership_weighted": True,
            "scope": "Scope 1 from owned emitting facilities in the sectors "
                     "listed. NOT total corporate emissions. Excludes Scope 2, "
                     "Scope 3, and any facility outside Climate TRACE "
                     "coverage. Totals cover complete years only; "
                     "partial_years is excluded from the total.",
            "coverage_warning": warning,
        }

    # -- tool 3 ---------------------------------------------------------------
    def get_sector_context(self, country_code, year=None):
        """EU ETS national total. Context only, never proof about a company."""
        rows = self.ets[self.ets["country_code"] == country_code]
        if rows.empty:
            return {"found": False, "country": country_code,
                    "note": f"No EU ETS data for country code {country_code}."}
        if year:
            rows = rows[rows["year"] == year]

        by_year = {int(k): round(float(v))
                   for k, v in rows.groupby("year")["value"].sum().items()
                   if k <= ETS_LAST_COMPLETE_YEAR}
        if not by_year:
            return {"found": False, "country": country_code,
                    "note": "No data for the requested year. "
                            f"{ETS_LAST_COMPLETE_YEAR + 1} is excluded as the "
                            "only gap-filled year in this EU ETS release; "
                            f"coverage runs 2005-{ETS_LAST_COMPLETE_YEAR}."}

        years = sorted(by_year)
        first, last = by_year[years[0]], by_year[years[-1]]
        single = len(years) == 1
        return {
            "found": True,
            "country": country_code,
            "by_year": by_year,
            "change_pct": (None if single
                           else round(100 * (last - first) / first, 1)),
            "period": (f"{years[0]}" if single
                       else f"{years[0]}-{years[-1]}"),
            "scope": "EU ETS verified emissions, all stationary "
                     "installations. NATIONAL AGGREGATE, not company data. "
                     "Excludes aviation.",
            "interpretation": "Assesses plausibility only. A claimed reduction "
                              "matching the national trend may reflect "
                              "sector-wide decarbonisation rather than company "
                              "action. change_pct is null when a single year "
                              "is requested \u2014 request the full series to "
                              "obtain a trend.",
        }

    # -- dispatch -------------------------------------------------------------
    def call(self, tool, args):
        """Run a tool by name. Used by the agent and by the MCP server."""
        if tool == "lookup_company":
            return {"matches": self.lookup_company(args["name"])}
        if tool == "get_emissions":
            return self.get_emissions(args["parent_name"], args.get("year"))
        if tool == "get_sector_context":
            return self.get_sector_context(args["country_code"],
                                           args.get("year"))
        return {"error": f"unknown tool {tool}"}


# Descriptions and schemas shown to the model. They say what each tool cannot
# do as clearly as what it can.
TOOL_SPECS = [
    {
        "name": "lookup_company",
        "description": (
            "Resolve a company name mentioned in an ESG claim to a Climate "
            "TRACE parent entity. Returns an empty match list if the company "
            "owns no tracked emitting facilities \u2014 common for retail, "
            "financial and service firms whose emissions are predominantly "
            "Scope 2 and 3."),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"]},
    },
    {
        "name": "get_emissions",
        "description": (
            "Return Scope 1 emissions from owned emitting facilities for a "
            "resolved Climate TRACE parent name, with annual breakdown, "
            "ownership weighting, sector coverage and an explicit coverage "
            "warning. These are NOT total corporate emissions: they exclude "
            "Scope 2, Scope 3, and any facility outside Climate TRACE's "
            "tracked sectors. Check the facilities count and coverage_warning "
            "before drawing any conclusion."),
        "input_schema": {
            "type": "object",
            "properties": {"parent_name": {"type": "string"},
                           "year": {"type": "integer"}},
            "required": ["parent_name"]},
    },
    {
        "name": "get_sector_context",
        "description": (
            "Return EU ETS verified emissions for a country's stationary "
            "installations, 2005 onwards, with total percentage change. Use "
            "when company-level data is unavailable or insufficient, to assess "
            "whether a claimed reduction is plausible against the national "
            "trend. This is NATIONAL AGGREGATE data and cannot confirm any "
            "company-specific figure. Country codes are ISO-2."),
        "input_schema": {
            "type": "object",
            "properties": {"country_code": {"type": "string"},
                           "year": {"type": "integer"}},
            "required": ["country_code"]},
    },
]

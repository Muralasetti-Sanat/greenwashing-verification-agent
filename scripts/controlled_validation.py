"""Run the agent on 12 claims from fictional companies. Uses the Claude API.

python scripts/controlled_validation.py

The run reported in the dissertation is saved in
data/controlled_validation.csv. A new run can differ slightly.
"""

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from greenwashing.agent import verify_claim  # noqa: E402
from greenwashing.demo import VALIDATION_CASES, demo_registry  # noqa: E402

load_dotenv(ROOT / ".env")
ets_file = ROOT / "data" / "ets_clean.csv"
registry = demo_registry(pd.read_csv(ets_file) if ets_file.exists() else None)

correct = 0
for company, claim, expected in VALIDATION_CASES:
    result = verify_claim(claim, company, registry)
    ok = result["verdict"] == expected
    correct += ok
    print(f"{'PASS' if ok else 'FAIL'}  {company}: expected {expected}, "
          f"got {result['verdict']} (confidence {result['confidence']})")
print(f"\n{correct}/{len(VALIDATION_CASES)} correct")

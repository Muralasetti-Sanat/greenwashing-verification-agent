"""Streamlit dashboard for the Greenwashing Severity Index.

streamlit run dashboard.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from greenwashing.agent import verify_claim
from greenwashing.demo import COMPANIES, VALIDATION_CASES, demo_registry
from greenwashing.scoring import ALPHA, BETA, VERDICT_WEIGHTS, gsi
from greenwashing.tools import Registry

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Greenwashing Severity Index", layout="wide")


@st.cache_data
def table(path):
    return pd.read_csv(ROOT / path)


@st.cache_resource
def registries():
    real = Registry.load()
    return real, demo_registry(real.ets)


@st.cache_resource
def classifier_model():
    from greenwashing import classifier
    return classifier.load(ROOT / "model")


def overview():
    st.title("Results on 109 real corporate claims")
    auc = table("results/auc_summary.csv").set_index("score")["roc_auc"]
    for col, name in zip(st.columns(3), auc.index):
        col.metric(f"{name}, ROC-AUC", f"{auc[name]:.3f}")

    st.subheader("Is the difference reliable?")
    st.caption("A difference counts as reliable only if its 95% interval "
               "stays above zero.")
    st.dataframe(table("results/bootstrap_comparison.csv").round(3),
                 hide_index=True)
    left, right = st.columns(2)
    left.image(str(ROOT / "figures/auc_comparison.png"))
    right.image(str(ROOT / "figures/verdict_vs_label.png"))


def validation():
    st.title("Controlled validation")
    st.caption("All companies here are fictional, so the right verdict is "
               "known in advance.")
    data = table("data/controlled_validation.csv")
    st.metric("Correct verdicts", f"{int(data['correct'].sum())} of {len(data)}")
    st.dataframe(data, hide_index=True)


def lookup():
    st.title("Explore the emissions registries")
    st.caption("These are the same tools the agent uses. No API key needed.")
    real, _ = registries()
    name = st.text_input("Company name", "E.ON SE")
    matches = real.lookup_company(name)
    if not matches:
        st.info("No tracked facilities found. This is common for retail, "
                "finance and service companies.")
    else:
        parent = st.selectbox("Match", [m[0] for m in matches])
        result = real.get_emissions(parent)
        if result["coverage_warning"]:
            st.warning(result["coverage_warning"])
        st.metric("Tracked facilities", result["facilities"])
        st.bar_chart(pd.Series({str(k): v for k, v in
                                result["by_year"].items()},
                               name="tonnes"))
        st.caption(result["scope"])


def live():
    st.title("Score a claim")
    examples = {f"{c}: {text}": (c, text) for c, text, _ in VALIDATION_CASES}
    company, claim = examples[st.selectbox("Fictional example", examples)]
    company = st.text_input("Company", company)
    claim = st.text_area("Claim", claim)
    if not st.button("Score claim", type="primary"):
        return
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.error("Set ANTHROPIC_API_KEY in .env to run the agent.")
        return

    real, demo = registries()
    with st.spinner("The agent is checking the registries..."):
        result = verify_claim(claim, company,
                              demo if company in COMPANIES else real)
    a, b, c = st.columns(3)
    a.metric("Verdict", result["verdict"])
    b.metric("Evidence", result.get("evidence_tier", "NONE"))
    c.metric("Confidence", f"{result.get('confidence', 0):.2f}")
    st.write(result.get("evidence", ""))
    st.write(result.get("reasoning", ""))
    with st.expander("Tool calls"):
        st.json(result["tool_calls"])

    if not (ROOT / "model").exists():
        st.info("Run scripts/train_classifier.py to add the classifier and "
                "get the full index.")
        return
    from greenwashing import classifier
    p = float(classifier.predict([claim], *classifier_model())[0])
    score = gsi(p, result["verdict"])
    if score is not None:
        weight = VERDICT_WEIGHTS[result["verdict"]]
        st.metric("Greenwashing Severity Index", f"{score:.3f}")
        st.caption(f"{ALPHA} x {p:.3f} (classifier) + "
                   f"{BETA} x {weight:.2f} (verdict)")


PAGES = {"Results": overview, "Controlled validation": validation,
         "Emissions lookup": lookup, "Score a claim": live}
PAGES[st.sidebar.radio("Page", list(PAGES))]()
st.sidebar.caption("This is a screening aid. A high score means a claim needs "
                   "human review, not that a company did something wrong.")

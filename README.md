# Greenwashing verification agent

Companies make many environmental claims. Some are backed by data, and some only sound good. This project scores how much a claim needs a closer look, by combining two signals:

1. **How the claim is written.** A fine-tuned ClimateBERT model scores the text.
2. **Whether the claim can be checked.** An AI agent looks for evidence in public emissions data and gives a verdict.

This was my MSc Business Analytics dissertation at Queen's University Belfast (2026).

**Tools:** Python, PyTorch, Hugging Face, Claude API, Model Context Protocol (MCP), pandas, scikit-learn, Streamlit

## Key results

Tested on 109 claims from real corporate reports, which I labelled by hand:

- Combining both signals beat the classifier alone: **ROC-AUC 0.734 against 0.675**. The gain is +0.058, with a 95% interval of [+0.031, +0.088].
- **The agent could not confirm or disprove any of the 109 real claims.** Public emissions data does not cover what most companies claim. This was an important finding.
- The agent was still useful, because its reason for *not* checking a claim was informative. Of the claims it called "not testable", 79% were greenwashing. Of those it called "out of scope", 88% were substantiated.
- On 12 claims from fictional companies, where the right answer was known, it got **11 correct**. It was least confident on the one it got wrong.
- I replayed all 143 recorded tool calls to check the agent's figures. **No figure was made up.**

![ROC-AUC comparison](figures/auc_comparison.png)

![Verdict against label](figures/verdict_vs_label.png)

## How it works

```mermaid
flowchart LR
    A[Company claim] --> B[ClimateBERT classifier]
    A --> C[Claude agent]
    C <--> D[lookup_company]
    C <--> E[get_emissions]
    C <--> F[get_sector_context]
    D --- G[(Climate TRACE)]
    E --- G
    F --- H[(EU ETS)]
    B -->|probability p| I[Severity index = 0.4p + 0.6V]
    C -->|verdict weight V| I
```

The agent chooses one of six verdicts. Two of them mean "I cannot check this", for different reasons:

| Verdict | Weight | Meaning |
|---|---|---|
| Contradicted | 1.00 | The data disagrees with the claim |
| Implausible | 0.85 | The data makes it unlikely |
| **Not testable** | 0.60 | The claim says nothing measurable |
| **Out of scope** | 0.50 | It is measurable, but this data cannot reach it |
| Plausible | 0.30 | The data is consistent with it |
| Supported | 0.00 | The data confirms it |

## Design choices

- **Limits travel with the data.** Every tool result says what it does not cover, so the agent sees the warning next to the number.
- **A wrong match is worse than no match.** Short company names must match almost exactly. This stops "Nestle" from matching "Neste Oyj".
- **Check the source data.** Adding up the EU ETS file as supplied makes Germany's 2023 emissions 4.74 times too high, because it contains nested subtotals. The cleaning step fixes this and has its own test.
- **Same tools, two ways in.** The agent and the MCP server use the same code, and a test checks that their results are identical.

## Try it

```bash
pip install -r requirements.txt

python scripts/evaluate.py       # recompute the main results, no API key needed
python -m pytest                 # run the tests, no API key needed
streamlit run dashboard.py       # open the dashboard
```

To run the agent, copy `.env.example` to `.env` and add your own Anthropic API key:

```bash
python scripts/controlled_validation.py
```

To train the classifier (a GPU or Apple Silicon helps):

```bash
pip install -r requirements-train.txt
python scripts/train_classifier.py
```

To use the tools from any MCP client, start `python mcp_server.py`.

## Project structure

```
greenwashing/     classifier, agent, tools and scoring
scripts/          data preparation, training and evaluation
tests/            12 tests, including a real MCP client and server
data/             emissions tables and anonymised results
dashboard.py      Streamlit dashboard
mcp_server.py     MCP server
```

## Limitations

- **It is a screening aid, not a judge.** Using "not testable" as a flag, it caught 73 of 75 greenwashing claims, but also flagged 19 of 34 substantiated ones.
- **The combination is not proven better than the agent alone.** That difference is +0.027, with an interval of [-0.087, +0.142].
- **The test set is small.** It has 109 claims from seven companies, labelled by one person (me).
- **The training data is partly synthetic.** Its claims and labels were written by a language model. ROC-AUC fell from 0.825 on that data to 0.675 on real claims.
- **Results can vary between runs.** I did not set the agent's temperature. In a repeat run, 107 of 109 verdicts were the same.
- **The index weights were not optimal.** I fixed them before testing. Other weights scored higher, but I did not change them, because that would mean tuning on the test set.

## About this repository

This is a cleaned version of my dissertation code. The agent prompt and tool logic are unchanged. The bootstrap uses a different random seed, so its intervals differ slightly from the report.

**AI use:** I used AI tools during the dissertation, in line with the university guidelines and as declared in the report. I used Claude to restructure the code for this repository, write its tests and draft this README.

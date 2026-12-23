# Data

| File | What it is | Source |
|---|---|---|
| `evaluation_results.csv` | Labels, agent verdicts and model scores for the 109 test claims | This project |
| `controlled_validation.csv` | Agent results on 12 claims from fictional companies | This project |
| `ct_own.csv` | Which parent company owns which facility | Climate TRACE v5.7.0 |
| `ct_annual.csv` | Emissions per facility per year | Climate TRACE v5.7.0 |
| `ets_clean.csv` | Verified emissions per country per year | EU ETS, European Environment Agency |

## Why the test claims have no names or text

The 109 claims come from real sustainability reports. I labelled them alone, for research. A label is not a finding that a company did something wrong, so I removed the company names and claim text and shuffled the order. The numbers are enough to reproduce the results.

## Credits

- **Climate TRACE** data is available under [CC BY 4.0](https://climatetrace.org/terms). I selected columns, combined 11 sectors and added months into years.
- **EU ETS** data is published by the [European Environment Agency](https://www.eea.europa.eu/en/legal-notice) under a CC BY licence. I kept one verified total per country per year.
- **EmeraldData**, used to train the classifier, is not included. `scripts/train_classifier.py` downloads it from [Hugging Face](https://huggingface.co/datasets/geoka/EmeraldData).

To rebuild the emissions tables from the raw downloads, run `scripts/prepare_data.py`.

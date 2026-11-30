# Identifying Pipeline Corrosion Risk Using ML for Integrity Management

Companion code for the Medium article
[Identifying Pipeline Corrosion Risk Using ML for Integrity Management](https://medium.com/@kyle-t-jones/identifying-pipeline-corrosion-risk-using-ml-for-integrity-management-f185ffd5e007).
The post as published is in [`article.md`](article.md).

## What the code computes

Among reported failures of carbon-steel gas transmission and gathering pipe, which were corrosion
failures? A classifier ranks incidents from attributes the pipe had before it failed, trained on
2010-2019 reports and tested on 2020-2025 reports.

Reports exist only for pipe that failed, so a score is not the probability that a pipe will fail
and the ranking is not an inspection list. The public data hold no in-line inspection, cathodic
protection or soil readings for pipe that did not fail.

- **Population.** PHMSA form F 7100.2 asks for diameter, wall, SMYS, seam and coating only when the
  item involved is pipe and the material is carbon steel. Over all reports these fields are filled
  in 93% of corrosion and 35% of other reports, so their gaps alone give the cause away. Within
  carbon-steel pipe reports they are filled in 96-100% for both, and the model uses only those.
- **Features.** Age at incident, diameter, wall, SMYS, maximum operating pressure, hoop stress at
  that pressure (Barlow) as a percentage of SMYS, seam, coating type, class location, HCA, on/offshore,
  pipeline function. Cause-specific parts of the form (corrosion and inspection questions, depth of
  cover, leak or rupture) are not read.
- **Evaluation.** The probability threshold comes from operator-grouped folds of the training years.
  The model stands beside logistic regression, three one-attribute rules and the base rate on the
  same test rows.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
# download the PHMSA export into data/ (see data/README.md)
uv run python -m corrosion_risk     # output.log and figures/
uv run pytest -q                    # offline, no download needed
```

`--phmsa FILE` or `MEDIUM_DATA_DIR=FOLDER` reads the export from elsewhere.

## Results

Test years 2020-2025: 305 incidents, 143 of them corrosion. From [`output.log`](output.log):

| Ranking | ROC AUC (95% interval) | Average precision | Corrosion in top 50 |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.800 (0.751-0.849) | 0.763 | 42.0 |
| Gradient boosting | 0.765 (0.711-0.817) | 0.755 | 42.0 |
| Offshore first | 0.609 (0.567-0.650) | 0.563 | 39.8 |
| Base rate | 0.500 | 0.469 | 23.4 |
| Thinnest wall first | 0.407 (0.343-0.470) | 0.417 | 15.8 |
| Oldest pipe first | 0.404 (0.338-0.469) | 0.409 | 15.0 |

Gradient boosting does not beat logistic regression, and listing offshore incidents first finds
nearly as many corrosion failures in the top 50. At the threshold chosen in training (0.659) the
boosted model reaches precision 0.844, recall 0.378 and F1 0.522; calling every incident corrosion
gives F1 0.638.

![Corrosion incidents found against list length](figures/corrosion_cause_ranking.png)

## Data

PHMSA Gas Transmission and Gathering Incident Data, January 2010 to present (public). The file has
staff contacts, so it is git-ignored and only the listed columns are read. `tests/fixtures/` holds
those columns for every fourth report.

## Rust benchmark

`benchmark_kernel.py` and `rust/` hold a logistic kernel in NumPy and Rust, run on random numbers.
It is a timing and parity benchmark and is not part of the analysis.

```bash
cd rust && cargo run --release -p identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_bench
uvx maturin develop --uv --release -m rust/py/Cargo.toml
uv run --no-sync python benchmark_rust.py
```

## Layout

```
src/corrosion_risk/   config, phmsa, model, plotting, cli
tests/                offline tests on a real fixture
data/README.md        how to get the export
rust/                 Rust benchmark
```

## License

MIT, see [LICENSE](LICENSE).

# Conformal Risk Credit Engine

Stress-test underwriting policies across two simulated recessions. Compare calibrated and uncalibrated default models, construct group-specific prediction sets and allocate a binary loan book under capital, parity and loss constraints.

[Research paper](PAPER.md) · [Monthly results](reports/monthly.csv) · [Policy grid](reports/frontier.csv) · [Offline audit](reports/index.html)

![Through-cycle risk audit](reports/figures/cycle.png)

## Run the audit

Download the repository and open **reports/index.html** in a browser. Plotly and all 52,800 synthetic records are embedded. Click a month to inspect the adaptive book. Change the loan number or jump to a manual review. The coverage selector changes the Pareto panel. Loan decisions always correspond to the 90% target and four-point demographic parity cap.

Alternatively, serve the checked-in report locally.

```sh
docker build -t credit .
docker run --rm -p 127.0.0.1:8080:8080 credit
```

Open http://127.0.0.1:8080 in your browser.

## Reproduce the study

Use Python 3.10 on Linux. The experiment runs on CPU with seed 42. No external datasets are required for the 48-month study.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m src.experiment
python -m src.report
python -m pytest -q
```

The experiment writes **monthly.csv** (six systems per month), **sweep.csv** (18 adaptive policies per month) and **loans.csv** (month and loan form the key) under reports. The report builder computes the nondominated policies, redraws both figures, embeds the dashboard and fills the tables in **paper.template.md**. Review the paper's interpretation if you change inputs or parameters. Keep the checked-in CSVs for offline audit tests. CI runs tests, regenerates the benchmark, checks constraints again and builds Docker.

To rerun in a container and keep generated reports on the host, run from the project root.

```sh
docker run --rm -v "$PWD/reports:/engine/reports" credit sh -c 'python -m src.experiment && python -m src.report && python -m pytest -q'
```

## Public data

```sh
python src/data/__init__.py
python -m pytest -q -m network
```

```python
from src.data import public

german = public("german")
taiwan = public("taiwan")
```

The loaders fetch the original UCI ZIP archives in memory. German class 2 maps to bad credit (1), a proxy label. Taiwan retains next-month default (1) and drops the customer identifier. Both frames expose a **default** column. These sources lack the longitudinal macro path used here. Live download tests are opt-in.

- Hofmann, H. [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI, CC BY 4.0.
- Yeh, I.-C. [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI, CC BY 4.0.

## Research modules

- **src/data** generates 12 warm-up and 48 test cohorts with hidden macro factors.
- **src/conformal** implements split, Mondrian, weighted quantiles with a test atom, density ratios, ACI, corrected batch CRC and online missed-loss feedback.
- **src/optimization** implements other-retail IRB risk weights and fractional binary optimization via SciPy HiGHS. Infeasible books return zero approvals and undefined RAROC.
- **src/experiment.py** fits the predictors, freezes scores and processes cohorts in time order. Outcome feedback arrives after each allocation.
- **tests** covers finite ranks, shifts, feedback, enumeration against MILP and independent reconciliation of all booked loans.

![Frontier](reports/figures/frontier.png)

## Interpretation

The adaptive system averages 91.42% coverage and a 3.82 percentage-point approval gap. At the second shock coverage falls to 68.45%. Monthly capital is a stylized performing other-retail minimum. The conformal scenario reserve assumes a budget for losses outside the prediction sets. Read the paper's conditions before interpreting the bound. The simulator assumes immediate complete outcomes, independent vintages and synthetic groups. Production use requires independent validation and local regulatory assessment.

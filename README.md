# Conformal Risk Credit Engine · v2

[![CI](https://github.com/nvttlearncode/conformal-risk-credit-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nvttlearncode/conformal-risk-credit-engine/actions/workflows/ci.yml)

Stress-test six underwriting systems through two recessions, replay delayed defaults and allocate portfolios under IRB capital, conformal loss and fairness constraints.

[Research paper](PAPER.md) · [20-seed results](reports/replications.csv) · [Recovery](reports/recovery.csv) · [UCI validation](reports/uci.csv) · [Policy frontier](reports/frontier.csv)

![Coverage and calibration across 20 seeds](reports/figures/cycle.png)

## Explore the dashboard

Download the repository and open **reports/index.html**. Plotly loads from its CDN, so Internet access is required. The charts embed aggregated results. For individual decisions, select **reports/loans.csv** in the local file picker. Serving the reports directory loads that file automatically.

```sh
docker build -t credit .
docker run --rm -p 127.0.0.1:8080:8080 credit
```

Visit http://127.0.0.1:8080. Select a metric or a point on the timeline, compare the two fairness policies and inspect UCI coverage. Loan review shows the 90% target, four-point demographic parity cap and seed 42. All loan-level records are synthetic.

## Reproduce v2

Use Python 3.10 on Linux. Run the commands from the repository root. The simulation uses CPU only. The replication and sweep commands write separate outputs.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m src.experiment
python -m src.experiment --sweep
python -m src.real
python -m src.report
python -m pytest -q
```

- **src.experiment** generates the 20 independent paths (seeds 42–61), six methods and replay for one-, three- and six-month delays. Outputs are **replications.csv** and **feedback.csv**.
- **src.experiment --sweep** solves 1,728 monthly portfolios on the seed-42 reference path, writing **monthly.csv**, **loans.csv** and **sweep.csv**. The binary optimizer accepts `fairness="demographic_parity"` or `fairness="equalized_odds"`. EO uses probability-weighted approval rates in the predicted repayment and default strata.
- **src.real** downloads the two UCI archives and writes batch-level **uci.csv**. It caches original archives as **.cache/uci/german.zip** and **.cache/uci/taiwan.zip**. For offline fitting, supply those two files in advance. For offline reporting, skip this command and use the committed UCI results.
- **src.report** computes Student intervals across seeds, restricted recovery waits and nondominated points. It renders the plots, dashboard and tables in **PAPER.md** from **paper.template.md**. Review the narrative when parameters change.
- **pytest** verifies the rank bound, feedback timing, soft EO, independent seed replay, all capital and fairness constraints, and loan-level reconciliation. Run `python -m pytest -q -m network` separately for live UCI downloads. CI reruns the 20-seed study, renders reports with the committed UCI and frontier inputs, audits the results and builds Docker.

## Findings and scope

At one-month delay the adaptive system averages 91.74% coverage with a 95% interval half-width of 0.10 percentage points. Worst-group coverage averages 89.59%. With six-month delay, simulated 30/60-day delinquency signals improve the mean time to confirmed recovery by 2.70 and 4.65 months in the two shocks. These estimates use known signal characteristics and recession-length censoring.

![Delayed label recovery](reports/figures/delay.png)

The auxiliary Pareto study compares demographic parity with soft equalized odds under a common capital budget. Soft EO depends on PD calibration. Actual outcome-conditional rates can differ under drift. The paper specifies the conditional loss reserve, performing other-retail IRB approximation, simulated pricing and validation limits.

![Policy frontiers](reports/figures/frontier.png)

## Public data

- Hofmann, H. [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI, CC BY 4.0. German class 2 maps to bad credit.
- Yeh, I.-C. [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI, CC BY 4.0. Taiwan excludes the customer ID and retains next-month defaults.

The experiment oversamples lower amounts in held-out populations. The sensitive field defines audit groups and is excluded from PD features. The two public cross sections lack realized bank profits and longitudinal delinquency follow-up for this experiment.

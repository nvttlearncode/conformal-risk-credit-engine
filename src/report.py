"""Build all publication artifacts exclusively from benchmark CSVs."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from plotly.offline import get_plotlyjs
from src.experiment import OUT

PALETTE = ["#566478", "#bb5024", "#7c52a3", "#267bc1", "#bb316a", "#007867"]


def aggregate(sweep):
    rows = sweep.groupby(["target", "epsilon"], as_index=False)[
        ["gap", "coverage", "raroc", "forecast"]
    ].mean()
    rows = rows.sort_values(["target", "gap", "raroc"], ascending=[True, True, False])
    rows["efficient"] = rows.groupby("target").raroc.transform(
        lambda v: v > v.cummax().shift(fill_value=-float("inf"))
    )
    return rows


def figures(monthly, policies):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b2bac3",
            "text.color": "#142e41",
            "axes.titleweight": "bold",
            "font.size": 10,
            "figure.dpi": 180,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for ax, key, title in zip(
        axes,
        ["coverage", "worst_group", "ece"],
        ["All applicants", "Worst group each month", "Calibration error"],
    ):
        for color, (name, rows) in zip(PALETTE, monthly.groupby("method", sort=False)):
            ax.plot(
                rows.month,
                rows[key],
                color=color,
                label=name,
                lw=2 if name.startswith("Adaptive") else 1.3,
                linestyle="--" if name == "Platt" else "-",
            )
        ax.set_title(title, loc="left")
        ax.set_xlim(1, 48)
        ax.grid(axis="y", alpha=0.22)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        for a, b in [(12, 17), (33, 40)]:
            ax.axvspan(a - 0.5, b + 0.5, color="#f9e7de", zorder=-2)
        if key != "ece":
            ax.axhline(0.9, color="grey", ls=":", lw=1)
    axes[0].legend(ncol=3, loc="lower left", frameon=True, fontsize=9)
    axes[-1].set_xlabel("Origination month  /  shaded intervals indicate recession")
    fig.savefig(OUT / "figures/cycle.png")
    plt.close(fig)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    main = policies[policies.target == 0.9]
    good = main[main.efficient]
    left.plot(good.gap, good.raroc, "o-", color=PALETTE[-1])
    for row in main.itertuples():
        if not row.efficient:
            left.scatter(row.gap, row.raroc, color=PALETTE[1], marker="x", s=55)
        left.annotate(
            f"{row.epsilon:.1%}",
            (row.gap, row.raroc),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    left.margins(x=0.13, y=0.2)
    left.set(
        title="Realized frontier · labels show gap limits",
        xlabel="Mean approval gap",
        ylabel="Mean realized RAROC",
    )
    for color, (target, rows) in zip(PALETTE, policies.groupby("target")):
        right.plot(
            rows.gap, rows.coverage, "o-", label=f"{target:.0%} target", color=color
        )
    right.set(
        title="Coverage across fairness limits",
        xlabel="Mean approval gap",
        ylabel="Empirical coverage",
    )
    right.legend(loc="center right", bbox_to_anchor=(1.01, 0.73), frameon=False)
    for ax in [left, right]:
        ax.grid(alpha=0.2)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(OUT / "figures/frontier.png")
    plt.close(fig)


def render():
    monthly, sweep, loans = [
        pd.read_csv(OUT / f"{name}.csv") for name in ["monthly", "sweep", "loans"]
    ]
    policies = aggregate(sweep)
    policies.to_csv(OUT / "frontier.csv", index=False)
    figures(monthly, policies)
    template = Path(__file__).with_name("dashboard.html").read_text()
    html = (
        template.replace("__MONTHLY__", monthly.to_json(orient="records"))
        .replace("__POLICIES__", policies.to_json(orient="records"))
        .replace(
            "__LOANS__",
            loans.drop(columns=["month", "loan"]).to_json(
                orient="values", double_precision=7
            ),
        )
    )
    (OUT / "index.html").write_text(html.replace("__PLOTLY__", get_plotlyjs()))
    summary = monthly.groupby("method")[
        [
            "coverage",
            "worst_group",
            "ece",
            "gap",
            "raroc",
            "shortfall",
            "ambiguous",
            "empty",
        ]
    ].mean()
    windows = monthly.assign(
        phase=monthly.month.map(
            lambda m: "I" if 12 <= m <= 17 else "II" if 33 <= m <= 40 else "Normal"
        )
    )
    phases = (
        windows.groupby(["phase", "method"])[
            ["coverage", "worst_group", "ece", "gap", "raroc", "shortfall"]
        ]
        .mean()
        .reset_index()
    )
    adaptive = monthly[monthly.alpha.notna()]
    checkpoints = adaptive[adaptive.month.isin([11, 12, 13, 14, 33, 34, 35, 39])][
        [
            "month",
            "default_rate",
            "coverage",
            "alpha",
            "q",
            "crc_loss",
            "review",
            "raroc",
        ]
    ]
    paper = Path("paper.template.md").read_text()
    for key, table in {
        "SUMMARY": summary.reset_index(),
        "PHASES": phases,
        "SWEEP": policies,
        "SHOCKS": checkpoints,
    }.items():
        paper = paper.replace(
            "@" + key + "@", table.to_markdown(index=False, floatfmt=".4f")
        )
    Path("PAPER.md").write_text(paper)


if __name__ == "__main__":
    render()

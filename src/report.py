"""Build all publication artifacts exclusively from benchmark CSVs."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import plotly.graph_objects as go
from src.statistics import aggregate, intervals, recovery, METRICS
from src.experiment import OUT

PALETTE = ["#566478", "#bb5024", "#7c52a3", "#267bc1", "#bb316a", "#007867"]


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
            ax.fill_between(
                rows.month,
                rows[key] - rows[key + "_ci"],
                rows[key] + rows[key + "_ci"],
                color=color,
                alpha=0.16,
            )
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
    axes[0].legend(
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.11),
        frameon=False,
        fontsize=9,
    )
    axes[-1].set_xlabel("Origination month  /  shaded intervals indicate recession")
    fig.savefig(OUT / "figures/cycle.png")
    plt.close(fig)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    main = policies[policies.target == 0.9]
    for metric, label, color in [
        ("demographic_parity", "Parity", PALETTE[5]),
        ("equalized_odds", "Soft EO", PALETTE[2]),
    ]:
        data = main[main.fairness == metric]
        good = data[data.efficient]
        bad = data[~data.efficient]
        left.plot(good.disparity, good.raroc, "o-", label=label, color=color)
        left.scatter(bad.disparity, bad.raroc, marker="x", color=color)
        right.plot(data.epsilon, data.gap, "o-", label=label, color=color)
    left.set(
        title="Realized frontier · 90% target",
        xlabel="Mean policy-specific gap",
        ylabel="Mean realized RAROC",
    )
    right.set(
        title="Common demographic parity audit",
        xlabel="Policy gap limit",
        ylabel="Mean approval gap",
    )
    for ax in [left, right]:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(OUT / "figures/frontier.png")
    plt.close(fig)


def delayed_chart(feedback):
    chart = go.Figure()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for (delay, proxy), rows in feedback.groupby(["delay", "proxy"]):
        if proxy and delay == 1:
            continue
        mean = rows.groupby("month").coverage.mean()
        label = f"{delay}m" + (" + proxy" if proxy else "")
        color = PALETTE[{1: 0, 3: 1, 6: 2}[delay]]
        chart.add_scatter(
            x=mean.index.tolist(),
            y=mean.tolist(),
            name=label,
            line=dict(color=color, dash="dash" if proxy else "solid"),
        )
        for ax, start, end in zip(axes, [12, 33], [17, 40]):
            ax.plot(
                mean.index, mean, label=label, color=color, ls="--" if proxy else "-"
            )
            ax.set_xlim(start - 2, end + 2)
            ax.axvspan(start - 0.5, end + 0.5, color="#f9e7de", zorder=-2)
            ax.axhline(0.9, ls=":", lw=0.6, color="black")
            ax.set_xlabel("Month")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_title(f"Shock at month {start}", loc="left")
    axes[0].set_ylabel("Mean coverage over 20 seeds")
    axes[0].legend(loc="lower left", ncol=2, fontsize=9)
    fig.savefig(OUT / "figures/delay.png")
    plt.close(fig)
    chart.update_layout(
        template=None,
        height=370,
        margin=dict(l=50, r=15, t=20, b=60),
        hovermode="x unified",
        yaxis_tickformat=".0%",
        legend_orientation="h",
    )
    return chart.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id="delayed",
        config={"responsive": True, "displaylogo": False},
    )


def estimate_table(rows, keys, columns):
    means, half = intervals(rows, keys, columns)
    table = means.copy()
    for col in columns:
        table[col] = [f"{m:.4f} ± {h:.4f}" for m, h in zip(means[col], half[col])]
    return table.reset_index()


def render():
    rep, feedback, sweep, real = [
        pd.read_csv(OUT / f"{name}.csv")
        for name in ["replications", "feedback", "sweep", "uci"]
    ]
    policies = aggregate(sweep)
    policies.to_csv(OUT / "frontier.csv", index=False)
    means, half = intervals(rep, ["method", "month"], METRICS)
    monthly = means.join(half.add_suffix("_ci")).reset_index()
    monthly = monthly.set_index("method").loc[rep.method.unique()].reset_index()
    figures(monthly, policies)
    uci = real.groupby(["dataset", "method"], as_index=False)[METRICS].mean()
    template = Path(__file__).with_name("dashboard.html").read_text()
    html = template.replace("__PLOTLY__", delayed_chart(feedback))
    for key, data in [("MONTHLY", monthly), ("POLICIES", policies), ("UCI", uci)]:
        html = html.replace(
            f"__{key}__", data.to_json(orient="records", double_precision=7)
        )
    if len(html.encode()) >= 400000:
        raise ValueError("Dashboard exceeds size limit")
    (OUT / "index.html").write_text(html)
    waits = recovery(feedback)
    waits.to_csv(OUT / "recovery.csv", index=False)
    paired = waits.pivot(
        index=["onset", "delay", "seed"], columns="proxy", values="wait"
    )
    gains = (paired[False] - paired[True]).rename("months_saved").reset_index()
    paired_ci = estimate_table(gains, ["onset", "delay"], ["months_saved"])
    rep["phase"] = rep.month.map(
        lambda m: "I" if 12 <= m <= 17 else "II" if 33 <= m <= 40 else "Normal"
    )
    paper = Path("paper.template.md").read_text()
    tables = {
        "SUMMARY": estimate_table(rep, ["method"], METRICS),
        "PHASES": rep.groupby(["phase", "method"], as_index=False)[METRICS].mean(),
        "SWEEP": policies[policies.target == 0.9].drop(columns="target"),
        "DELAY": estimate_table(
            feedback, ["delay", "proxy"], ["coverage", "ambiguous", "missed"]
        ),
        "RECOVERY": waits.groupby(["onset", "delay", "proxy"], as_index=False)[
            ["wait", "censored"]
        ].mean(),
        "GAINS": paired_ci,
        "UCI": uci,
        "SHIFT": real.groupby("dataset", as_index=False)[
            ["total", "train_amount", "test_amount", "train_default", "test_default"]
        ].mean(),
    }
    for key, table in tables.items():
        paper = paper.replace(
            "@" + key + "@", table.to_markdown(index=False, floatfmt=".4f")
        )
    Path("PAPER.md").write_text(paper)


if __name__ == "__main__":
    render()

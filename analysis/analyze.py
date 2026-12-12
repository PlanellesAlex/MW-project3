"""Turn raw experiment results into tables and figures for the report.

Usage:
    .venv/bin/python analysis/analyze.py --input output/results.csv --outdir output/analysis
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SOLVER_LABELS = {"cpo": "CP Optimizer", "cpsat": "OR-Tools CP-SAT",
                 "mip_highs": "MIP (HiGHS)", "mip_cplex": "MIP (CPLEX)"}
SOLVER_ORDER = ["cpo", "cpsat", "mip_highs", "mip_cplex"]
COLORS = {"cpo": "#1f77b4", "cpsat": "#2ca02c", "mip_highs": "#d62728", "mip_cplex": "#9467bd"}


def load_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for column in ["time_limit", "seed", "objective", "bound", "gap", "runtime", "lower_bound"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["feasible"] = df["status"].isin(["OPTIMAL", "FEASIBLE"])
    df["optimal"] = df["status"].eq("OPTIMAL")
    df["valid"] = df["valid"].eq("yes")
    return df


def add_reference_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Gap relative to the best objective found for each instance by any run."""
    best = (df[df["feasible"]]
            .groupby("instance")["objective"].min()
            .rename("best_known"))
    df = df.join(best, on="instance")
    df["reference_gap"] = (df["objective"] - df["best_known"]) / df["best_known"]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (solver, size, time_limit), group in df.groupby(["solver", "size", "time_limit"]):
        feasible = group[group["feasible"]]
        rows.append({
            "solver": solver,
            "size": size,
            "time_limit": time_limit,
            "runs": len(group),
            "feasible_pct": 100 * group["feasible"].mean(),
            "optimal_pct": 100 * group["optimal"].mean(),
            "mean_gap": feasible["gap"].mean(),
            "mean_reference_gap": feasible["reference_gap"].mean(),
            "median_runtime": group["runtime"].median(),
            "valid_pct": 100 * group.loc[group["feasible"], "valid"].mean()
            if group["feasible"].any() else 0.0,
        })
    summary = pd.DataFrame(rows)
    order = {size: position for position, size in enumerate(["j30", "j60", "j90", "j120"])}
    summary = summary.sort_values(
        ["size", "time_limit", "solver"],
        key=lambda column: column.map(order) if column.name == "size" else column
    ).reset_index(drop=True)
    return summary


def overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (solver, time_limit), group in df.groupby(["solver", "time_limit"]):
        feasible = group[group["feasible"]]
        rows.append({
            "solver": solver,
            "time_limit": time_limit,
            "runs": len(group),
            "feasible_pct": 100 * group["feasible"].mean(),
            "optimal_pct": 100 * group["optimal"].mean(),
            "mean_gap": feasible["gap"].mean(),
            "mean_reference_gap": feasible["reference_gap"].mean(),
            "median_runtime": group["runtime"].median(),
        })
    return pd.DataFrame(rows).sort_values(["time_limit", "solver"])


SIZE_ORDER = ["j30", "j60", "j90", "j120"]


def _fmt(value, digits=3):
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def latex_table(summary: pd.DataFrame, time_limit: int) -> str:
    subset = summary[summary["time_limit"] == time_limit]
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Solver & Size & Feasible \% & Optimal \% & Mean gap & Mean ref. gap & Med. time (s) \\",
             r"\midrule"]
    sizes = [size for size in SIZE_ORDER if size in set(subset["size"])]
    for position, size in enumerate(sizes):
        for solver in SOLVER_ORDER:
            row = subset[(subset["size"] == size) & (subset["solver"] == solver)]
            if row.empty:
                continue
            row = row.iloc[0]
            lines.append(
                f"{SOLVER_LABELS.get(solver, solver)} & {size} & "
                f"{row['feasible_pct']:.0f} & {row['optimal_pct']:.0f} & "
                f"{_fmt(row['mean_gap'])} & {_fmt(row['mean_reference_gap'])} & "
                f"{_fmt(row['median_runtime'], 1)} \\\\")
        if position != len(sizes) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def plot_optimal_by_size(df: pd.DataFrame, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, time_limit in zip(axes, sorted(df["time_limit"].unique())):
        subset = df[df["time_limit"] == time_limit]
        sizes = [x for x in SIZE_ORDER if x in set(subset["size"])]
        width = 0.8 / len(SOLVER_ORDER)
        for k, solver in enumerate(SOLVER_ORDER):
            data = subset[subset["solver"] == solver]
            if data.empty:
                continue
            values = [100 * data[data["size"] == size]["optimal"].mean() for size in sizes]
            positions = [x + (k - (len(SOLVER_ORDER) - 1) / 2) * width for x in range(len(sizes))]
            ax.bar(positions, values, width=width, label=SOLVER_LABELS.get(solver, solver),
                   color=COLORS.get(solver))
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_title(f"Time limit: {int(time_limit)} s")
        ax.set_xlabel("Instance set")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% solved to proven optimality")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reference_gap(df: pd.DataFrame, path: str):
    feasible = df[df["feasible"]].copy()
    sizes = [x for x in SIZE_ORDER if x in set(feasible["size"])]
    fig, ax = plt.subplots(figsize=(9, 4))
    data, labels, colors = [], [], []
    for size in sizes:
        for solver in SOLVER_ORDER:
            subset = feasible[(feasible["size"] == size) & (feasible["solver"] == solver)]
            if subset.empty:
                continue
            data.append(subset["reference_gap"].values)
            labels.append(f"{size}\n{SOLVER_LABELS.get(solver, solver)}")
            colors.append(COLORS.get(solver))
    box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Gap to best objective found")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_time_limit_effect(summary: pd.DataFrame, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for solver in SOLVER_ORDER:
        subset = summary[summary["solver"] == solver]
        if subset.empty:
            continue
        for time_limit, linestyle in zip(sorted(subset["time_limit"].unique()), ["--", "-"]):
            order = {size: pos for pos, size in enumerate(SIZE_ORDER)}
            data = subset[subset["time_limit"] == time_limit].copy()
            data["size_order"] = data["size"].map(order)
            data = data.sort_values("size_order")
            axes[0].plot(data["size"], data["optimal_pct"], marker="o", linestyle=linestyle,
                         color=COLORS.get(solver),
                         label=f"{SOLVER_LABELS.get(solver, solver)} {int(time_limit)}s")
            axes[1].plot(data["size"], data["mean_reference_gap"], marker="o", linestyle=linestyle,
                         color=COLORS.get(solver))
    axes[0].set_ylabel("% proven optimal")
    axes[1].set_ylabel("Mean gap to best known")
    for ax in axes:
        ax.set_xlabel("Instance set")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/results.csv")
    parser.add_argument("--outdir", default="output/analysis")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = add_reference_gap(load_results(args.input))
    summary = summarize(df)
    overall = overall_summary(df)

    summary.to_csv(os.path.join(args.outdir, "summary_by_size.csv"), index=False)
    overall.to_csv(os.path.join(args.outdir, "summary_overall.csv"), index=False)
    for time_limit in sorted(df["time_limit"].unique()):
        with open(os.path.join(args.outdir, f"table_tl{int(time_limit)}.tex"), "w") as file:
            file.write(latex_table(summary, time_limit))

    plot_optimal_by_size(df, os.path.join(args.outdir, "fig_optimal_by_size.png"))
    plot_reference_gap(df, os.path.join(args.outdir, "fig_reference_gap.png"))
    plot_time_limit_effect(summary, os.path.join(args.outdir, "fig_time_limit.png"))

    pd.set_option("display.width", 200)
    print("=== overall ===")
    print(overall.to_string(index=False))
    print("\n=== by size ===")
    print(summary.to_string(index=False))
    print(f"\nartifacts written to {args.outdir}")


if __name__ == "__main__":
    main()

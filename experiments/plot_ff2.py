import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Seaborn Style & Palette
sns.set_style("whitegrid")
palette = [
    "#004E9F",  # UBblue
    "#FCBA00",  # UByellow
    "#909085",  # UBgrey1
    "#2ca02c",  # Grün
    "#17becf",  # Türkis
]
sns.set_palette(palette)

def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def rank_results(results):
    """
    Rank results: first by num_vehicles, then by cost.
    Treat None as infinity (worst).
    """
    def safe_val(x):
        return float("inf") if x is None else x

    return sorted(
        results,
        key=lambda r: (
            safe_val(r["final_solution"].get("num_vehicles")),
            safe_val(r["final_solution"].get("cost")),
        ),
    )

def plot_top5_scatter(results, problem_name, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    ranked = rank_results(results)
    top5 = ranked[:5]

    xs = [r["final_solution"]["num_vehicles"] for r in top5]
    ys = [r["final_solution"]["cost"] for r in top5]
    delays = [r["final_solution"]["accumulated_delays"] for r in top5]  # Accumulated delays for each result
    labels = [
        rf"$\tau_{{\mathrm{{time}}}}={r['parameters']['tightness_threshold']}, "
        rf"\tau_{{\mathrm{{cap}}}}={r['parameters']['capacity_threshold']}$"
        for r in top5
    ]

    plt.figure(figsize=(10, 6))
    colors = palette[:len(top5)]
    scatter = plt.scatter(xs, ys, s=100, marker="o", c=colors, alpha=0.9)

    # Add bars for delays
    for i, delay in enumerate(delays):
        plt.bar(xs[i], delay, width=0.2, color=colors[i], edgecolor="black", alpha=0.6)

    plt.xlabel("Number of Vehicles")
    plt.ylabel("Solution Cost")
    plt.title(f"{problem_name} – Top 5 Parameter Combinations")
    plt.grid(True, alpha=0.3)

    # Add legend with parameter combos
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=lab,
                   markerfacecolor=col, markersize=8)
        for lab, col in zip(labels, colors)
    ]
    plt.legend(
        handles, labels,
        title=r"Top 5 $(\tau_{\mathrm{time}}, \tau_{\mathrm{cap}})$",
        loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=2, frameon=True
    )

    outpath = os.path.join(outdir, f"{problem_name}_top5.pdf")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

    print(f"[DONE] Saved top 5 scatter plot for {problem_name} -> {outpath}")

def plot_delays(all_results_per_problem, outdir="plots"):
    """
    Plot accumulated delays for all problems.
    Legend shows (τ_time, τ_cap) param values for the best solution.
    """
    os.makedirs(outdir, exist_ok=True)

    problems = []
    delays = []
    labels = []

    for problem, results in all_results_per_problem.items():
        ranked = rank_results(results)
        best = ranked[0]
        problems.append(problem)
        delays.append(best["final_solution"]["accumulated_delays"])
        labels.append(
            rf"$\tau_{{\mathrm{{time}}}}={best['parameters']['tightness_threshold']}, "
            rf"\tau_{{\mathrm{{cap}}}}={best['parameters']['capacity_threshold']}$"
        )

    # Check the delays before plotting
    for i, delay in enumerate(delays):
        print(f"Top {i + 1} Delay: {delay}")

    plt.figure(figsize=(10, 6))
    colors = palette[:len(problems)]
    bars = plt.bar(
        problems, delays, color=colors, alpha=0.9,
        edgecolor="black", linewidth=0.8
    )

    plt.ylabel("Accumulated Delays")
    plt.title("Accumulated Delays (Best Parameter Combination per Problem)")
    plt.xticks(rotation=0, ha="center")
    plt.grid(axis="y", alpha=0.3)

    # Legend: param combo for each problem
    plt.legend(
        bars, labels,
        title=r"Best $(\tau_{\mathrm{time}}, \tau_{\mathrm{cap}})$",
        loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=2, frameon=True
    )

    outpath = os.path.join(outdir, f"all_problems_accumulated_delays.pdf")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

    print(f"[DONE] Saved accumulated delays plot -> {outpath}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_ff2.py <json_file1> <json_file2> ...")
        sys.exit(1)

    json_files = sys.argv[1:]
    all_results_per_problem = {}

    for filepath in json_files:
        problem_name = os.path.splitext(os.path.basename(filepath))[0]
        results = load_results(filepath)
        all_results_per_problem[problem_name] = results
        plot_top5_scatter(results, problem_name, outdir="plots")

    # Global delays plot
    plot_delays(all_results_per_problem, outdir="plots")

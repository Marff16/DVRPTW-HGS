# plot_results.py

import json
import os
import sys
import matplotlib.pyplot as plt
from collections import defaultdict
import itertools


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def group_results(all_results):
    """
    Gruppiert Ergebnisse nach Problem und Commit-Level.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for res in all_results:
        problem = res["problem"]
        commit_level = res.get("commit_level", 0.0)
        grouped[problem][commit_level].append(res)
    return grouped


def get_param_key(res):
    return f"p_a={res['parameters']['p_a']}, p_na={res['parameters'].get('p_na')}"


def plot_results(all_results, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    grouped = group_results(all_results)

    color_cycle = itertools.cycle(plt.cm.tab10.colors)  # 10 diskrete Farben
    param_colors = {}

    def get_param_color(param_key):
        if param_key not in param_colors:
            param_colors[param_key] = next(color_cycle)
        return param_colors[param_key]

    for problem, commit_dict in grouped.items():
        for commit_level, results in commit_dict.items():
            # --- Plot 1: Vehicles ---
            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                x = [entry["iters"] for entry in res["logs"]["vehicles"]]
                y = [entry["num_vehicles"] for entry in res["logs"]["vehicles"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                for xi, yi, fi in zip(x, y, feas):
                    edge = "black" if not fi else "none"
                    plt.scatter(
                        xi, yi, color=color, edgecolors=edge, label=key if xi == x[0] else ""
                    )

            plt.xlabel("Iteration")
            plt.ylabel("Number of Vehicles")
            plt.title(f"{problem} - Commit Level {commit_level} - Vehicles")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{problem}_cl{commit_level}_vehicles.png"))
            plt.close()

            # --- Plot 2: Costs ---
            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                x = [entry["iters"] for entry in res["logs"]["costs"]]
                y = [entry["cost"] for entry in res["logs"]["costs"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                for xi, yi, fi in zip(x, y, feas):
                    edge = "black" if not fi else "none"
                    plt.scatter(
                        xi, yi, color=color, edgecolors=edge, label=key if xi == x[0] else ""
                    )

                # horizontale Linie = finale Lösungskosten
                optimal = res["final_solution"]["cost"]
                plt.axhline(optimal, linestyle="--", color=color, alpha=0.5)

            plt.xlabel("Iteration")
            plt.ylabel("Solution Cost")
            plt.title(f"{problem} - Commit Level {commit_level} - Costs")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{problem}_cl{commit_level}_costs.png"))
            plt.close()

    print(f"Plots saved in {outdir}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_results.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    results = load_results(filepath)
    plot_results(results, outdir="plots")

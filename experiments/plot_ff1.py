# plot_ff1.py

import json
import os
import sys
import matplotlib.pyplot as plt
from collections import defaultdict
import itertools
from datetime import datetime
import matplotlib.ticker as ticker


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
        print(problem)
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

    # aktuelle Uhrzeit für Dateinamen
    timestamp = datetime.now().strftime("%H%M%S")

    for problem, commit_dict in grouped.items():
        for commit_level, results in commit_dict.items():
            # ------------------------
            # Plot 1: Vehicles
            # ------------------------
            # max_iters bestimmen
            max_iters = 0
            for res in results:
                xs = [entry["iters"] for entry in res["logs"]["vehicles"]]
                if xs:
                    max_iters = max(max_iters, max(xs))

            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                x = [entry["iters"] for entry in res["logs"]["vehicles"]]
                y = [entry["num_vehicles"] for entry in res["logs"]["vehicles"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                # nur feasible behalten
                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]

                if not x:
                    continue

                # extend bis max_iters
                if x[-1] < max_iters:
                    x.append(max_iters)
                    y.append(y[-1])

                plt.step(x, y, where="post", color=color, label=key, alpha=0.9)

                # horizontale Linie für finale Fahrzeuganzahl (Baseline)
                optimal_nv = res["final_solution"]["num_vehicles"]
                plt.axhline(optimal_nv, linestyle="--", color=color, alpha=0.5)

            plt.xlabel("Iteration")
            plt.ylabel("Number of Vehicles")
            plt.title(f"{problem} - Commit Level {commit_level*100}% - Vehicles")
            plt.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,  # mehrere Spalten, wenn viele Parameter
                frameon=True
            )
            plt.grid(True, alpha=0.3)
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(nbins=15))
            plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(1))
            plt.tight_layout()
            plt.savefig(
                os.path.join(outdir, f"{problem}_cl{commit_level}_vehicles_{timestamp}.pdf")
            )
            plt.close()

            # ------------------------
            # Plot 2: Costs
            # ------------------------
            # max_iters bestimmen
            max_iters = 0
            for res in results:
                xs = [entry["iters"] for entry in res["logs"]["costs"]]
                if xs:
                    max_iters = max(max_iters, max(xs))

            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                x = [entry["iters"] for entry in res["logs"]["costs"]]
                y = [entry["cost"] for entry in res["logs"]["costs"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                # nur feasible behalten
                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]

                if not x:
                    continue

                # extend bis max_iters
                if x[-1] < max_iters:
                    x.append(max_iters)
                    y.append(y[-1])

                plt.step(x, y, where="post", color=color, label=key, alpha=0.9)

                # horizontale Linie für finale Lösungskosten
                optimal = res["final_solution"]["cost"]
                plt.axhline(optimal, linestyle="--", color=color, alpha=0.5)

            plt.xlabel("Iteration")
            plt.ylabel("Solution Cost")
            plt.title(f"{problem} - Commit Level {commit_level*100}% - Costs")
            plt.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,  # mehrere Spalten, wenn viele Parameter
                frameon=True
            )
            plt.grid(True, alpha=0.3)
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(nbins=15))
            plt.gca().yaxis.set_major_locator(ticker.MaxNLocator(nbins=15))
            plt.tight_layout()
            plt.savefig(
                os.path.join(outdir, f"{problem}_cl{commit_level}_costs_{timestamp}.pdf")
            )
            plt.close()

    print(f"Plots saved in {outdir}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_results.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    results = load_results(filepath)
    plot_results(results, outdir="plots")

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
        commit_level = res.get("commit_level", 0.0)
        grouped[problem][commit_level].append(res)
    return grouped


def get_param_key(res):
    return f"p_a={res['parameters']['p_a']}, p_na={res['parameters'].get('p_na')}"


def find_last_change(results, log_key, value_key):
    """
    Findet den letzten Iterationspunkt, an dem sich ein Wert geändert hat.
    results: Liste der Result-Dicts
    log_key: z.B. "vehicles" oder "costs"
    value_key: z.B. "num_vehicles" oder "cost"
    """
    last_change = 0
    for res in results:
        entries = res["logs"][log_key]
        if not entries:
            continue

        xs = [e["iters"] for e in entries]
        ys = [e[value_key] for e in entries]
        feas = [e["feasible"] for e in res["logs"]["feasible"]]

        xs = [xi for xi, fi in zip(xs, feas) if fi]
        ys = [yi for yi, fi in zip(ys, feas) if fi]

        if len(xs) < 2:
            continue

        prev = ys[0]
        for xi, yi in zip(xs[1:], ys[1:]):
            if yi != prev:   # Änderung erkannt
                last_change = max(last_change, xi)
            prev = yi

    return last_change


def plot_results(all_results, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    grouped = group_results(all_results)

    # 5 stark kontrastierende Farben
    strong_colors = [
        "#1f77b4",  # Blau
        "#d62728",  # Rot
        "#2ca02c",  # Grün
        "#9467bd",  # Lila
        "#17becf",  # Cyan
    ]

    color_cycle = itertools.cycle(strong_colors)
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
            # Print final solution values
            # ------------------------
            for res in results:
                print(f"{problem} (CL={commit_level}): "
                      f"Final cost = {res['final_solution']['cost']}, "
                      f"Final vehicles = {res['final_solution']['num_vehicles']}")

            # ------------------------
            # Plot 1: Vehicles (diff to final)
            # ------------------------
            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)

                final_nv = res["final_solution"]["num_vehicles"]

                x = [entry["iters"] for entry in res["logs"]["vehicles"]]
                y = [entry["num_vehicles"] - final_nv for entry in res["logs"]["vehicles"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                # nur feasible behalten
                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]

                if not x:
                    continue

                plt.step(x, y, where="post", color=color, label=key, alpha=0.7)

            # baseline line at 0
            plt.axhline(0, linestyle="--", color="black", alpha=0.7)

            plt.xlabel("Iteration")
            plt.ylabel("Δ Vehicles (vs. final)")
            plt.title(f"{problem} - Commit Level {commit_level*100:.0f}% - Vehicles Δ")
            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                plt.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=2,
                    frameon=True
                )
            plt.grid(True, alpha=0.3)
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(nbins=15))
            plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(1))

            # x-Achse auf letzten Änderungszeitpunkt beschränken
            xmax_data = find_last_change(results, "vehicles", "num_vehicles")
            if xmax_data > 0:
                plt.xlim(left=0, right=xmax_data * 1.05)

            plt.tight_layout()
            plt.savefig(
                os.path.join(outdir, f"{problem}_cl{commit_level}_vehicles_{timestamp}.pdf")
            )
            plt.close()

            # ------------------------
            # Plot 2: Costs (diff to final)
            # ------------------------
            plt.figure(figsize=(8, 5))
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)

                final_cost = res["final_solution"]["cost"]

                x = [entry["iters"] for entry in res["logs"]["costs"]]
                y = [entry["cost"] - final_cost for entry in res["logs"]["costs"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                # nur feasible behalten
                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]

                if not x:
                    continue

                plt.step(x, y, where="post", color=color, label=key, alpha=0.7)

            # baseline line at 0
            plt.axhline(0, linestyle="--", color="black", alpha=0.7)

            plt.xlabel("Iteration")
            plt.ylabel("Δ Cost (vs. final)")
            plt.title(f"{problem} - Commit Level {commit_level*100:.0f}% - Costs Δ")
            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                plt.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=2,
                    frameon=True
                )
            plt.grid(True, alpha=0.3)
            plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(nbins=15))
            plt.gca().yaxis.set_major_locator(ticker.MaxNLocator(nbins=15))

            # x-Achse auf letzten Änderungszeitpunkt beschränken
            xmax_data = find_last_change(results, "costs", "cost")
            if xmax_data > 0:
                plt.xlim(left=0, right=xmax_data * 1.05)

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

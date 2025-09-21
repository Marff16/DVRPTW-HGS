# plot_ff1.py

import json
import os
import sys
import math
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


def find_last_change_single(res, log_key, value_key):
    """
    Findet den letzten Iterationspunkt, an dem sich ein Wert für EIN Result geändert hat.
    """
    entries = res["logs"][log_key]
    if not entries:
        return 0

    xs = [e["iters"] for e in entries]
    ys = [e[value_key] for e in entries]
    feas = [e["feasible"] for e in res["logs"]["feasible"]]

    xs = [xi for xi, fi in zip(xs, feas) if fi]
    ys = [yi for yi, fi in zip(ys, feas) if fi]

    if len(xs) < 2:
        return 0

    last_change = 0
    prev = ys[0]
    for xi, yi in zip(xs[1:], ys[1:]):
        if yi != prev:   # Verbesserung erkannt
            last_change = max(last_change, xi)
        prev = yi

    return last_change


def plot_results(all_results, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    grouped = group_results(all_results)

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

    timestamp = datetime.now().strftime("%H%M%S")

    for problem, commit_dict in grouped.items():
        agg_vehicles = defaultdict(float)
        agg_costs = defaultdict(float)

        # statt nur max → Summe + Count für Durchschnitt
        last_improvement_sum = defaultdict(int)
        last_improvement_count = defaultdict(int)

        for commit_level, results in commit_dict.items():
            # ---- Plot Vehicles Δ ----
            plt.figure(figsize=(8, 5))
            xmax_all = 0
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                final_nv = res["final_solution"]["num_vehicles"]

                x = [entry["iters"] for entry in res["logs"]["vehicles"]]
                y = [entry["num_vehicles"] - final_nv for entry in res["logs"]["vehicles"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]
                if not x:
                    continue

                plt.step(x, y, where="post", color=color, label=key, alpha=0.7)

                if y:
                    agg_vehicles[key] += y[-1]

                # last improvement für vehicles
                last_nv_change = find_last_change_single(res, "vehicles", "num_vehicles")
                last_cost_change = find_last_change_single(res, "costs", "cost")
                last_imp = max(last_nv_change, last_cost_change)

                last_improvement_sum[key] += last_imp
                last_improvement_count[key] += 1
                xmax_all = max(xmax_all, last_imp)

            plt.axhline(0, linestyle="--", color="black", alpha=0.7)
            plt.xlabel("Iteration")
            plt.ylabel("Δ Vehicles (vs. final)")
            plt.title(f"{problem} - Commit Level {commit_level*100:.0f}% - Vehicles Δ")

            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                           ncol=2, frameon=True)

            plt.grid(True, alpha=0.3)

            if xmax_all > 0:
                xmax_rounded = math.ceil(xmax_all / 100) * 100
                plt.xlim(left=0, right=xmax_rounded)

            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{problem}_cl{commit_level}_vehicles_{timestamp}.pdf"))
            plt.close()

            # ---- Plot Costs Δ ----
            plt.figure(figsize=(8, 5))
            xmax_all = 0
            for res in results:
                key = get_param_key(res)
                color = get_param_color(key)
                final_cost = res["final_solution"]["cost"]

                x = [entry["iters"] for entry in res["logs"]["costs"]]
                y = [entry["cost"] - final_cost for entry in res["logs"]["costs"]]
                feas = [entry["feasible"] for entry in res["logs"]["feasible"]]

                x = [xi for xi, fi in zip(x, feas) if fi]
                y = [yi for yi, fi in zip(y, feas) if fi]
                if not x:
                    continue

                plt.step(x, y, where="post", color=color, label=key, alpha=0.7)

                if y:
                    agg_costs[key] += y[-1]

                # last improvement ist schon oben berechnet (vehicles+costs zusammen)

                xmax_all = max(xmax_all, last_imp)

            plt.axhline(0, linestyle="--", color="black", alpha=0.7)
            plt.xlabel("Iteration")
            plt.ylabel("Δ Cost (vs. final)")
            plt.title(f"{problem} - Commit Level {commit_level*100:.0f}% - Costs Δ")

            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                           ncol=2, frameon=True)

            plt.grid(True, alpha=0.3)

            if xmax_all > 0:
                xmax_rounded = math.ceil(xmax_all / 100) * 100
                plt.xlim(left=0, right=xmax_rounded)

            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{problem}_cl{commit_level}_costs_{timestamp}.pdf"))
            plt.close()

        # --- Aggregierte Balkenplots ---
        # Vehicles
        plt.figure(figsize=(8, 5))
        plt.bar(list(agg_vehicles.keys()), list(agg_vehicles.values()),
                color=[get_param_color(l) for l in agg_vehicles.keys()], alpha=0.8)
        plt.ylabel("Summed Final Δ Vehicles")
        plt.title(f"{problem} - Aggregated Final Δ Vehicles per Param Combo")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{problem}_agg_vehicles_{timestamp}.pdf"))
        plt.close()

        # Costs
        plt.figure(figsize=(8, 5))
        plt.bar(list(agg_costs.keys()), list(agg_costs.values()),
                color=[get_param_color(l) for l in agg_costs.keys()], alpha=0.8)
        plt.ylabel("Summed Final Δ Costs")
        plt.title(f"{problem} - Aggregated Final Δ Costs per Param Combo")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{problem}_agg_costs_{timestamp}.pdf"))
        plt.close()

        # Average Last Improvement
        avg_last_improvement = {
            k: (last_improvement_sum[k] / last_improvement_count[k])
            for k in last_improvement_sum.keys()
        }

        plt.figure(figsize=(8, 5))
        plt.bar(list(avg_last_improvement.keys()), list(avg_last_improvement.values()),
                color=[get_param_color(l) for l in avg_last_improvement.keys()], alpha=0.8)
        plt.ylabel("Average Last Improvement Iteration")
        plt.title(f"{problem} - Average last improvement for p_a & p_na")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{problem}_avg_last_improvement_{timestamp}.pdf"))
        plt.close()

    print(f"Plots saved in {outdir}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_ff1.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    results = load_results(filepath)
    plot_results(results, outdir="plots")

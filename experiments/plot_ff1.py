import json
import os
import sys
import math
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime
import seaborn as sns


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
    p_a = res['parameters']['p_a']
    p_na = res['parameters'].get('p_na')

    if p_na is None:
        return f"p_a={p_a}, p_na=None"
    else:
        return f"p_a={p_a}, p_na={1 - p_a}"


def format_param_label(key: str) -> str:
    """
    Wandelt den param_key in ein schönes LaTeX-Label um.
    Beispiel: 'p_a=0.5, p_na=0.2' -> '$p_a=0.5, p_{na}=0.2$'
    """
    return key.replace("p_a", r"$p_a$").replace("p_na", r"$p_{na}$")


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

    # Farbpalette: UB + deep
    palette = [
        "#004E9F",  # UBblue
        "#FCBA00",  # UByellow
        "#909085",  # UBgrey1
        "#2ca02c",  # deep Grün
        "#17becf",  # deep Türkis
    ]

    sns.set_style("whitegrid")
    sns.set_palette(palette)
    param_colors = {}

    def get_param_color(param_key):
        if param_key not in param_colors:
            param_colors[param_key] = palette[len(param_colors) % len(palette)]
        return param_colors[param_key]

    for problem, commit_dict in grouped.items():
        short_name = problem.split("-")[0]
        problem_dir = os.path.join(outdir, short_name)
        os.makedirs(problem_dir, exist_ok=True)

        agg_vehicles = defaultdict(float)
        agg_costs = defaultdict(float)
        last_improvement_sum = defaultdict(int)
        last_improvement_count = defaultdict(int)

        for commit_level, results in commit_dict.items():
            # ---- Plot Δ Vehicles ----
            plt.figure(figsize=(8, 5))
            xmax_all, ymax_all = 0, 0
            for res in results:
                key = get_param_key(res)
                final_nv = res["final_solution"]["num_vehicles"]

                # Farbregel: None = schwarz
                if res["parameters"].get("p_na") is None:
                    color = "#000000"
                else:
                    color = get_param_color(key)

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
                    ymax_all = max(ymax_all, max(y))

                last_nv_change = find_last_change_single(res, "vehicles", "num_vehicles")
                last_cost_change = find_last_change_single(res, "costs", "cost")
                last_imp = max(last_nv_change, last_cost_change)

                last_improvement_sum[key] += last_imp
                last_improvement_count[key] += 1
                xmax_all = max(xmax_all, last_imp)

            plt.axhline(0, linestyle="--", color="black", alpha=0.7)
            plt.xlabel("Iteration")
            plt.ylabel("Δ Vehicles (vs. final)")
            plt.title(f"{short_name} - Commit Level {commit_level*100:.0f}% - Vehicles Δ")

            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                labels = [format_param_label(l) for l in labels]
                plt.legend(handles, labels, loc="upper center",
                           bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)

            plt.grid(True, alpha=0.3)
            if xmax_all > 0:
                xmax_rounded = math.ceil(xmax_all / 100) * 100
                plt.xlim(left=0, right=xmax_rounded)
            if ymax_all > 0:
                ymax_rounded = math.ceil(ymax_all / 10) * 10
                plt.ylim(0, ymax_rounded)

            plt.tight_layout()
            plt.savefig(os.path.join(problem_dir, f"{short_name}_cl{commit_level}_vehicles.pdf"))
            plt.close()

            # ---- Plot Δ Costs ----
            plt.figure(figsize=(8, 5))
            xmax_all, ymax_all = 0, 0
            for res in results:
                key = get_param_key(res)
                final_cost = res["final_solution"]["cost"]

                # Farbregel: None = schwarz
                if res["parameters"].get("p_na") is None:
                    color = "#000000"
                else:
                    color = get_param_color(key)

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
                    ymax_all = max(ymax_all, max(y))

                xmax_all = max(xmax_all, last_imp)

            plt.axhline(0, linestyle="--", color="black", alpha=0.7)
            plt.xlabel("Iteration")
            plt.ylabel("Δ Cost (vs. final)")
            plt.title(f"{short_name} - Commit Level {commit_level*100:.0f}% - Costs Δ")

            handles, labels = plt.gca().get_legend_handles_labels()
            if handles:
                labels = [format_param_label(l) for l in labels]
                plt.legend(handles, labels, loc="upper center",
                           bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)

            plt.grid(True, alpha=0.3)
            if xmax_all > 0:
                xmax_rounded = math.ceil(xmax_all / 100) * 100
                plt.xlim(left=0, right=xmax_rounded)
            if ymax_all > 0:
                ymax_rounded = math.ceil(ymax_all / 10) * 10
                plt.ylim(0, ymax_rounded)

            plt.tight_layout()
            plt.savefig(os.path.join(problem_dir, f"{short_name}_cl{commit_level}_costs.pdf"))
            plt.close()

        # --- Aggregierte Plots ---
        vehicle_counts = defaultdict(int)
        cost_counts = defaultdict(int)

        pa_with_none = set()
        all_param_keys = []

        for commit_level, results in commit_dict.items():
            for res in results:
                p_a_val = res["parameters"].get("p_a")
                p_na_val = res["parameters"].get("p_na")

                if p_na_val is None:
                    pa_with_none.add(p_a_val)
                    continue  # None-Kombis nicht aufnehmen

                key = get_param_key(res)
                all_param_keys.append(key)

                if "final_solution" in res and res["final_solution"]["num_vehicles"] is not None:
                    vehicle_counts[key] += 1
                if "final_solution" in res and res["final_solution"]["cost"] is not None:
                    cost_counts[key] += 1

        all_param_keys = list(dict.fromkeys(all_param_keys))

        avg_vehicles = {}
        avg_costs = {}
        avg_last_improvement = {}

        for key in all_param_keys:
            abs_nv = (agg_vehicles[key] / vehicle_counts[key]) if vehicle_counts[key] > 0 else 0
            abs_cost = (agg_costs[key] / cost_counts[key]) if cost_counts[key] > 0 else 0
            last_imp = (last_improvement_sum[key] / last_improvement_count[key]) if \
                last_improvement_count[key] > 0 else 0

            final_nv = results[0]["final_solution"]["num_vehicles"]
            final_cost = results[0]["final_solution"]["cost"]

            avg_vehicles[key] = (abs_nv / final_nv * 100) if final_nv > 0 else 0
            avg_costs[key] = (abs_cost / final_cost * 100) if final_cost > 0 else 0
            avg_last_improvement[key] = last_imp

        def plot_bar(data_dict, ylabel, title, fname, is_percent=False):
            plt.figure(figsize=(8, 5))
            colors = []
            for key in data_dict.keys():
                pa_val = float(key.split(",")[0].split("=")[1])
                if pa_val in pa_with_none:
                    colors.append("#004E9F")  # schwarz, wenn p_a auch mit None existiert
                else:
                    color = get_param_color(key)
                    color = "#004E9F"
                    colors.append(color)

            keys = list(data_dict.keys())
            values = list(data_dict.values())

            plt.bar(keys, values, color=colors, edgecolor="black", linewidth=0.8, alpha=0.95, width=0.5)

            # X-Achsenlabels schön machen
            plt.xticks(range(len(keys)), [format_param_label(k) for k in keys],
                       rotation=30, ha="right")

            plt.ylabel(ylabel + (" [%]" if is_percent else ""))
            plt.title(title)
            plt.subplots_adjust(bottom=0.3)

            if values:
                ymax = max(values)
                ymax_rounded = math.ceil(ymax / 10) * 10 if ymax > 0 else 10
                plt.ylim(0, ymax_rounded)

            plt.savefig(os.path.join(problem_dir, fname))
            plt.close()

        # Vehicles (%)
        plot_bar(
            avg_vehicles,
            "Average Final Δ Vehicles",
            f"{short_name} - Avg Final Δ Vehicles (%)",
            f"{short_name}_avg_vehicles.pdf",
            is_percent=True
        )

        # Costs (%)
        plot_bar(
            avg_costs,
            "Average Final Δ Costs",
            f"{short_name} - Avg Final Δ Costs (%)",
            f"{short_name}_avg_costs.pdf",
            is_percent=True
        )

        # Last Improvement (absolute Iteration)
        plot_bar(
            avg_last_improvement,
            "Average Last Improvement Iteration",
            f"{short_name} - Avg Last Improvement",
            f"{short_name}_avg_last_improvement.pdf"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_ff1.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    results = load_results(filepath)
    plot_results(results, outdir="plots")

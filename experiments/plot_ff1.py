import json
import os
import sys
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
import numpy as np


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def get_param_key(res):
    p_a = res['parameters']['p_a']
    p_na = res['parameters'].get('p_na')
    if p_na is None:
        return None  # ausschließen
    return f"p_a={p_a}, p_na={round(1 - p_a, 2)}"


def format_param_label(key: str) -> str:
    return key.replace("p_a", r"$p_a$").replace("p_na", r"$p_{na}$")


def find_last_change_single(res, log_key, value_key):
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
        if yi != prev:
            last_change = max(last_change, xi)
        prev = yi

    return last_change


def average_logs(all_results, key):
    """
    Mittelt Werte über alle Instanzen für einen Log-Key ("diversity" oder "dist").
    """
    iters = sorted({entry["iters"] for res in all_results for entry in res["logs"].get(key, [])})
    avg_values = []

    for it in iters:
        vals = []
        for res in all_results:
            for entry in res["logs"].get(key, []):
                if entry["iters"] == it:
                    if key == "diversity":
                        vals.append(entry["diversity"])
                    elif key == "dist":
                        vals.append(entry["amount_feasible"])
        if not vals:
            continue

        if key == "diversity":
            avg_values.append((it, np.mean(vals)))
        elif key == "dist":
            avg_values.append((it, np.mean(vals)))

    return avg_values


def average_logs_by_param(all_results, key):
    """
    Mittelt Werte über alle Instanzen je p_a/p_na-Kombination.
    Gibt dict: {param_key: [(iter, value), ...]} zurück.
    """
    grouped = defaultdict(list)
    for res in all_results:
        param_key = get_param_key(res)
        if param_key is None:
            continue

        iters = sorted({entry["iters"] for entry in res["logs"].get(key, [])})
        series = []
        for it in iters:
            vals = []
            for entry in res["logs"].get(key, []):
                if entry["iters"] == it:
                    if key == "diversity":
                        vals.append(entry["diversity"])
                    elif key == "dist":
                        vals.append(entry["amount_feasible"])
            if vals:
                series.append((it, np.mean(vals)))
        grouped[param_key].append(series)

    # Mittel über Instanzen pro Kombination
    averaged = {}
    for key, runs in grouped.items():
        if not runs:
            continue
        all_iters = sorted({it for run in runs for (it, _) in run})
        avg_series = []
        for it in all_iters:
            vals = []
            for run in runs:
                for (xi, yi) in run:
                    if xi == it:
                        vals.append(yi)
            if vals:
                avg_series.append((it, np.mean(vals)))
        averaged[key] = avg_series
    return averaged


def plot_grouped_results(all_results, outdir="plots", group_name="Group"):
    group_dir = os.path.join(outdir, group_name)
    os.makedirs(group_dir, exist_ok=True)

    sns.set_style("whitegrid")

    # --- Aggregation containers ---
    vehicle_sums = defaultdict(float)
    cost_sums = defaultdict(float)
    last_imp_sums = defaultdict(float)
    counts = defaultdict(int)

    all_final_nv = []
    all_final_costs = []
    all_last_imps = []

    for res in all_results:
        key = get_param_key(res)
        if key is None:
            continue

        final_nv = res["final_solution"]["num_vehicles"]
        final_cost = res["final_solution"]["cost"]

        all_final_nv.append(final_nv)
        all_final_costs.append(final_cost)

        if res["logs"]["vehicles"]:
            last_nv = res["logs"]["vehicles"][-1]["num_vehicles"]
            delta_nv = last_nv - final_nv
            vehicle_sums[key] += delta_nv / final_nv * 100 if final_nv > 0 else 0

        if res["logs"]["costs"]:
            last_cost = res["logs"]["costs"][-1]["cost"]
            delta_cost = last_cost - final_cost
            cost_sums[key] += delta_cost / final_cost * 100 if final_cost > 0 else 0

        last_nv_change = find_last_change_single(res, "vehicles", "num_vehicles")
        last_cost_change = find_last_change_single(res, "costs", "cost")
        last_imp = max(last_nv_change, last_cost_change)
        last_imp_sums[key] += last_imp
        all_last_imps.append(last_imp)

        counts[key] += 1

    avg_vehicles = {k: vehicle_sums[k] / counts[k] for k in counts}
    avg_costs = {k: cost_sums[k] / counts[k] for k in counts}
    avg_last_imp = {k: last_imp_sums[k] / counts[k] for k in counts}

    mean_nv = sum(all_final_nv) / len(all_final_nv) if all_final_nv else 0
    mean_cost = sum(all_final_costs) / len(all_final_costs) if all_final_costs else 0
    mean_last_imp = sum(all_last_imps) / len(all_last_imps) if all_last_imps else 0

    def sort_keys(keys):
        return sorted(keys, key=lambda k: float(k.split(",")[0].split("=")[1]))

    def plot_bar(data_dict, ylabel, title, fname, legend_text=None, is_percent=False):
        fig, ax = plt.subplots(figsize=(8, 5))
        keys = sort_keys(list(data_dict.keys()))
        values = [data_dict[k] for k in keys]
        colors = ["#004E9F"] * len(keys)

        ax.bar(keys, values, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([format_param_label(k) for k in keys],
                           rotation=30, ha="right")
        ax.set_ylabel(ylabel + (" [%]" if is_percent else ""))
        ax.set_title(title)

        # Y-Achse immer bei 0 starten
        ymin = 0
        ymax = max(values) * 1.1 if values else 0
        if ymax <= ymin:  # Fallback wenn alle Werte 0
            ymax = 1
        ax.set_ylim(ymin, ymax)

        # Legendenbox
        if legend_text:
            ax.text(
                0.75, 1.05, legend_text,
                transform=ax.transAxes,
                ha="left", va="bottom",
                fontsize=10,
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.3")
            )

        plt.subplots_adjust(bottom=0.25, right=0.8)
        plt.savefig(os.path.join(group_dir, fname))
        plt.close(fig)

    # --- Balkenplots ---
    plot_bar(
        avg_vehicles, "Average Δ Vehicles",
        f"{group_name} - Avg Δ Vehicles (%)",
        f"{group_name}_avg_vehicles.pdf",
        legend_text=f"Ø Initial Vehicles = {mean_nv:.1f}", is_percent=True
    )

    plot_bar(
        avg_costs, "Average Δ Costs",
        f"{group_name} - Avg Δ Costs (%)",
        f"{group_name}_avg_costs.pdf",
        legend_text=f"Ø Initial Cost = {mean_cost:.1f}", is_percent=True
    )

    plot_bar(
        avg_last_imp, "Average Last Improvement Iteration",
        f"{group_name} - Avg Last Improvement",
        f"{group_name}_avg_last_improvement.pdf"
    )

    # --- Diversity global ---
    div_vals = average_logs(all_results, "diversity")
    if div_vals:
        xs, ys = zip(*div_vals)
        plt.figure()
        plt.plot(xs, ys, label="Average Diversity (BPD)", color="#004E9F")
        plt.xlabel("Iterations")
        plt.ylabel("Diversity (BPD)")
        plt.title(f"{group_name} - Diversity over Iterations")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_diversity.pdf"))
        plt.close()

    # --- Feasible global ---
    dist_vals = average_logs(all_results, "dist")
    if dist_vals:
        xs = [v[0] for v in dist_vals]
        feas = [v[1] for v in dist_vals]
        plt.figure()
        plt.plot(xs, feas, label="Average Feasible Fraction", color="green")
        plt.xlabel("Iterations")
        plt.ylabel("Feasible Fraction")
        plt.title(f"{group_name} - Feasible Fraction over Iterations")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_feasible.pdf"))
        plt.close()

    # --- Diversity per Combination ---
    div_by_param = average_logs_by_param(all_results, "diversity")
    if div_by_param:
        plt.figure(figsize=(8, 5))
        for key, series in div_by_param.items():
            xs, ys = zip(*series)
            plt.plot(xs, ys, label=format_param_label(key))
        plt.xlabel("Iterations")
        plt.ylabel("Diversity (BPD)")
        plt.title(f"{group_name} - Diversity per Combination")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_diversity_per_combo.pdf"))
        plt.close()

    # --- Feasible per Combination ---
    dist_by_param = average_logs_by_param(all_results, "dist")
    if dist_by_param:
        plt.figure(figsize=(8, 5))
        for key, series in dist_by_param.items():
            xs, ys = zip(*series)
            plt.plot(xs, ys, label=format_param_label(key))
        plt.xlabel("Iterations")
        plt.ylabel("Feasible Fraction")
        plt.title(f"{group_name} - Feasible Fraction per Combination")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_feasible_per_combo.pdf"))
        plt.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_ff1.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    group_name = os.path.splitext(os.path.basename(filepath))[0]
    results = load_results(filepath)
    plot_grouped_results(results, outdir="plots", group_name=group_name)

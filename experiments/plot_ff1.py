import json
import os
import sys
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
import numpy as np

# ---------- Feste Farbpalette & Mapping ----------
palette = [
    "#004E9F",  # UBblue
    "#FCBA00",  # UByellow
    "#909085",  # UBgrey1
    "#2ca02c",  # Grün
    "#17becf",  # Türkis
    "#d62728",  # Rot (zusätzlich / Fallback)
]

# Reihung & feste Farbzuteilung für die 5 gewünschten Kombinationen
ORDERED_PARAM_KEYS = [
    "p_a=1.00, p_na=0.00",
    "p_a=0.75, p_na=0.25",
    "p_a=0.50, p_na=0.50",
    "p_a=0.25, p_na=0.75",
    "p_a=0.00, p_na=1.00",
]

COLOR_MAP = {
    ORDERED_PARAM_KEYS[0]: palette[0],
    ORDERED_PARAM_KEYS[1]: palette[1],
    ORDERED_PARAM_KEYS[2]: palette[2],
    ORDERED_PARAM_KEYS[3]: palette[3],
    ORDERED_PARAM_KEYS[4]: palette[4],
}
FALLBACK_COLOR = palette[5]  # Für nicht vorgesehene Kombinationen

sns.set_style("whitegrid")
sns.set_palette(palette)


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def canonical_param_key(p_a_val, p_na_val=None):
    """
    Liefert einen kanonischen Key 'p_a=X.XX, p_na=Y.YY' (zwei Nachkommastellen).
    Falls p_na_val None ist, wird p_na = 1 - p_a gesetzt.
    """
    if p_na_val is None:
        p_na_val = 1.0 - float(p_a_val)
    pa = f"{float(p_a_val):.2f}"
    pna = f"{float(p_na_val):.2f}"
    return f"p_a={pa}, p_na={pna}"


def get_param_key(res):
    """
    Extrahiert p_a / p_na aus res['parameters'] und gibt den kanonischen Key zurück.
    p_na wird, falls nicht vorhanden, als 1 - p_a angenommen.
    """
    p_a = res["parameters"]["p_a"]
    p_na = res["parameters"].get("p_na")
    return canonical_param_key(p_a, p_na)


def format_param_label(key: str) -> str:
    # Ersetzt p_a -> $p_a$ und p_na -> $p_{na}$ für Achsen/Legenden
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
    Für "dist": Skalierung auf 0–100 %.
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
                        vals.append(entry["amount_feasible"] * 100)  # 0–100 %
        if not vals:
            continue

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
        if not param_key:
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
                        vals.append(entry["amount_feasible"] * 100)  # 0–100 %
            if vals:
                series.append((it, np.mean(vals)))
        grouped[param_key].append(series)

    # Mittel über Instanzen pro Kombination
    averaged = {}
    for k, runs in grouped.items():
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
        averaged[k] = avg_series
    return averaged


def sort_param_keys(keys):
    """
    Sortiert Keys nach der gewünschten festen Reihenfolge.
    Nicht vorgesehene Keys werden hinten angehängt (alphabetisch).
    """
    order_index = {k: i for i, k in enumerate(ORDERED_PARAM_KEYS)}
    known = [k for k in keys if k in order_index]
    unknown = [k for k in keys if k not in order_index]
    known_sorted = sorted(known, key=lambda k: order_index[k])
    unknown_sorted = sorted(unknown)
    return known_sorted + unknown_sorted


def color_for_key(key):
    return COLOR_MAP.get(key, FALLBACK_COLOR)


def plot_grouped_results(all_results, outdir="plots", group_name="Group"):
    group_dir = os.path.join(outdir, group_name)
    os.makedirs(group_dir, exist_ok=True)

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
        if not key:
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

    def plot_bar(data_dict, ylabel, title, fname, legend_text=None, is_percent=False):
        fig, ax = plt.subplots(figsize=(8, 5))
        keys = sort_param_keys(list(data_dict.keys()))
        values = [data_dict[k] for k in keys]
        colors = [color_for_key(k) for k in keys]

        ax.bar(range(len(keys)), values, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([format_param_label(k) for k in keys], rotation=30, ha="right")
        ax.set_ylabel(ylabel + (" [%]" if is_percent else ""))
        ax.set_title(title)

        ymin = 0
        ymax = max(values) * 1.1 if values else 0
        if ymax <= ymin:
            ymax = 1
        ax.set_ylim(ymin, ymax)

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
        avg_vehicles, "Ø Δ Fahrzeuge",
        f"{group_name} – Ø Δ Fahrzeuge (%)",
        f"{group_name}_avg_vehicles.pdf",
        legend_text=f"Ø Initiale Fahrzeuge = {mean_nv:.1f}", is_percent=True
    )

    plot_bar(
        avg_costs, "Ø Δ Fahrtkosten",
        f"{group_name} – Ø Δ Fahrtkosten (%)",
        f"{group_name}_avg_costs.pdf",
        legend_text=f"Ø Initiale Fahrtkosten = {mean_cost:.1f}", is_percent=True
    )

    plot_bar(
        avg_last_imp, "Ø Letzte Verbesserungs-Iteration",
        f"{group_name} – Ø Letzte Verbesserung",
        f"{group_name}_avg_last_improvement.pdf"
    )

    # --- Diversity global ---
    div_vals = average_logs(all_results, "diversity")
    if div_vals:
        xs, ys = zip(*div_vals)
        plt.figure()
        plt.plot(xs, ys, label="Ø Diversität (BPD)", color=palette[0])
        plt.xlabel("Iterationen")
        plt.ylabel("Diversität (BPD)")
        plt.title(f"{group_name} – Diversität über Iterationen")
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
        plt.plot(xs, feas, label="Ø Anteil zulässiger Lösungen", color=palette[3])  # Grün
        plt.xlabel("Iterationen")
        plt.ylabel("Zulässiger Anteil [%]")
        plt.title(f"{group_name} – Anteil zulässiger Lösungen über Iterationen")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_feasible.pdf"))
        plt.close()

    # --- Diversity per Combination (mit fester Farbzuteilung) ---
    div_by_param = average_logs_by_param(all_results, "diversity")
    if div_by_param:
        plt.figure(figsize=(8, 5))
        for key in sort_param_keys(list(div_by_param.keys())):
            series = div_by_param[key]
            xs, ys = zip(*series)
            plt.plot(xs, ys, label=format_param_label(key), color=color_for_key(key))
        plt.xlabel("Iterationen")
        plt.ylabel("Diversität (BPD)")
        plt.title(f"{group_name} – Diversität je Kombination")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_diversity_per_combo.pdf"))
        plt.close()

    # --- Feasible per Combination (mit fester Farbzuteilung) ---
    dist_by_param = average_logs_by_param(all_results, "dist")
    if dist_by_param:
        plt.figure(figsize=(8, 5))
        for key in sort_param_keys(list(dist_by_param.keys())):
            series = dist_by_param[key]
            xs, ys = zip(*series)
            plt.plot(xs, ys, label=format_param_label(key), color=color_for_key(key))
        plt.xlabel("Iterationen")
        plt.ylabel("Zulässiger Anteil [%]")
        plt.title(f"{group_name} – Anteil zulässiger Lösungen je Kombination")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(group_dir, f"{group_name}_feasible_per_combo.pdf"))
        plt.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Aufruf: python plot_ff1.py <path_to_json>")
        sys.exit(1)

    filepath = sys.argv[1]
    group_name = os.path.splitext(os.path.basename(filepath))[0]
    results = load_results(filepath)
    plot_grouped_results(results, outdir="plots", group_name=group_name)

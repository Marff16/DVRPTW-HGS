import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter

# Seaborn Style & Palette
sns.set_style("whitegrid")
palette = [
    "#004E9F",  # UBblue
    "#FCBA00",  # UByellow
    "#909085",  # UBgrey1
    "#2ca02c",  # Grün
    "#17becf",  # Türkis
    "#d62728",  # Rot (zusätzlich)
]
sns.set_palette(palette)


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_jitter(xs, ys, jitter_strength=0.1):
    """
    Falls mehrere Punkte auf denselben Koordinaten liegen:
    -> verteile sie leicht um das Zentrum herum.
    """
    coords = list(zip(xs, ys))
    counts = Counter(coords)

    xs_j, ys_j = [], []
    for (x, y) in coords:
        n = counts[(x, y)]
        if n > 1:
            # polarer Versatz für eindeutige Platzierung
            angle = np.random.uniform(0, 2*np.pi)
            radius = np.random.uniform(0, jitter_strength)
            xs_j.append(x + radius * np.cos(angle))
            ys_j.append(y + radius * np.sin(angle))
            # Zähler verringern, damit weitere Punkte anders verschoben werden
            counts[(x, y)] -= 1
        else:
            xs_j.append(x)
            ys_j.append(y)
    return xs_j, ys_j


def plot_thresholds(results, problem_name, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    # Gruppiere Ergebnisse nach time_threshold
    grouped = {}
    for r in results:
        if "final_solution" not in r or r.get("error"):
            continue
        tau = r["parameters"]["tightness_threshold"]
        num_veh = r["final_solution"].get("num_vehicles")
        cost = r["final_solution"].get("cost")

        if num_veh is None or cost is None:
            continue

        # bestes Ergebnis pro Schwelle
        if tau not in grouped:
            grouped[tau] = (num_veh, cost)
        else:
            prev_num_veh, prev_cost = grouped[tau]
            if (num_veh < prev_num_veh) or (num_veh == prev_num_veh and cost < prev_cost):
                grouped[tau] = (num_veh, cost)

    if not grouped:
        print(f"[WARN] No valid results for {problem_name}")
        return

    # ---- Scatterplot ----
    fig, ax = plt.subplots(figsize=(8, 6))

    xs, ys, labels = [], [], []
    for tau, (x, y) in sorted(grouped.items()):
        xs.append(x)
        ys.append(y)
        labels.append(rf"$\tau_{{time}}={tau}$")

    # Jitter nur falls Überlappung
    xs, ys = apply_jitter(xs, ys, jitter_strength=0.15)

    colors = palette[:len(xs)]

    for x, y, col, lab in zip(xs, ys, colors, labels):
        ax.scatter(x, y, s=150, c=col, label=lab,
                   edgecolor="black", linewidth=0.8, alpha=0.9)

    ax.set_xlabel("Number of Vehicles")
    ax.set_ylabel("Solution Cost")
    ax.set_title(f"{problem_name} – Results by Time Threshold")
    ax.grid(True, alpha=0.3)

    # Achsenbereich automatisch eng setzen
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    ax.set_xlim(xmin - 1, xmax + 1)
    ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + 0.05 * (ymax - ymin))

    ax.legend(loc="best")

    plt.tight_layout()
    outpath = os.path.join(outdir, f"{problem_name}_thresholds_scatter.pdf")
    plt.savefig(outpath)
    plt.close()

    print(f"[DONE] Plot saved to {outpath}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_thresholds.py <json_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    problem_name = os.path.splitext(os.path.basename(filepath))[0]
    results = load_results(filepath)
    plot_thresholds(results, problem_name, outdir="plots")

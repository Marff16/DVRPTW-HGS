import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter, defaultdict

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


def apply_circular_jitter_scaled(xs, ys, x_range, y_range, jitter_strength=0.05):
    """
    Wendet kreisförmiges Jitter im normierten Raum an,
    damit Kreise trotz unterschiedlicher Achsenskalierung rund erscheinen.
    """
    coords = list(zip(xs, ys))
    counts = Counter(coords)

    xs_j, ys_j = [], []
    duplicates = set()

    grouped = defaultdict(list)
    for i, coord in enumerate(coords):
        grouped[coord].append(i)

    for (x, y), indices in grouped.items():
        n = len(indices)
        if n == 1:
            xs_j.append(x)
            ys_j.append(y)
        else:
            duplicates.add((x, y))
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            radius = jitter_strength  # Prozent vom Achsenbereich
            for angle in angles:
                dx = radius * x_range * np.cos(angle)
                dy = radius * y_range * np.sin(angle)
                xs_j.append(x + dx)
                ys_j.append(y + dy)

    return xs_j, ys_j, duplicates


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

    # Achsenbereich automatisch eng setzen, mit Mindestskala
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    # Mindestbereiche erzwingen
    x_range = max(5, xmax - xmin)  # mindestens 10 breit
    y_range = max(5, ymax - ymin)   # mindestens 5 hoch

    # ---- Jitter erst nach Skalierung anwenden ----
    xs, ys, duplicates = apply_circular_jitter_scaled(xs, ys, x_range, y_range, jitter_strength=0.05)

    colors = palette[:len(xs)]

    for x, y, col, lab in zip(xs, ys, colors, labels):
        ax.scatter(x, y, s=80, c=col, label=lab,
                   edgecolor="black", linewidth=0.6, alpha=0.9)

    # Markiere Duplikat-Zentren mit schwarzem "x"
    for (x, y) in duplicates:
        ax.scatter(x, y, marker="x", c="black", s=100, linewidth=1.2, label=None)

    ax.set_xlabel("Number of Vehicles")
    ax.set_ylabel("Solution Cost")
    ax.set_title(f"{problem_name} – Results by Time Threshold")
    ax.grid(True, alpha=0.3)

    ax.set_xlim(xmin - 0.1 * x_range, xmin + 1.1 * x_range)
    ax.set_ylim(ymin - 0.05 * y_range, ymin + 1.05 * y_range)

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

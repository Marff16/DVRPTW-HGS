import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import defaultdict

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

    # --- Definiere feste Farbzuteilung ---
    tau_values = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]  # erwartete thresholds
    tau_colors = {tau: palette[i % len(palette)] for i, tau in enumerate(tau_values)}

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

        # bestes Ergebnis pro Schwelle speichern
        if tau not in grouped:
            grouped[tau] = (num_veh, cost)
        else:
            prev_num_veh, prev_cost = grouped[tau]
            if (num_veh < prev_num_veh) or (num_veh == prev_num_veh and cost < prev_cost):
                grouped[tau] = (num_veh, cost)

    if not grouped:
        print(f"[WARN] Keine gültigen Ergebnisse für {problem_name}")
        return

    # ---- Scatterplot ----
    fig, ax = plt.subplots(figsize=(8, 6))

    xs, ys, labels, cols = [], [], [], []
    for tau in sorted(grouped.keys()):
        x, y = grouped[tau]
        xs.append(x)
        ys.append(y)
        labels.append(rf"$\tau_{{time}}={tau}$")
        cols.append(tau_colors.get(tau, "gray"))  # fallback auf grau

    # Achsenbereich vorberechnen
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    # Mindestbereiche erzwingen
    x_range = max(10, xmax - xmin)
    y_range = max(5, ymax - ymin)

    # Achsen mit Puffer fixieren (+1/+5)
    xmax += 1
    ymax += 5
    ax.set_xlim(xmin - 0.1 * x_range, xmax)
    ax.set_ylim(ymin - 0.05 * y_range, ymax)

    # ---- Jitter nach fixierten Achsenlimits anwenden ----
    xs, ys, duplicates = apply_circular_jitter_scaled(
        xs, ys, x_range, y_range, jitter_strength=0.02
    )

    # Punkte einzeichnen mit fester Farbzuordnung
    for x, y, col, lab in zip(xs, ys, cols, labels):
        ax.scatter(x, y, s=80, c=col, label=lab,
                   edgecolor="black", linewidth=0.6, alpha=0.9)

    # Markiere Duplikat-Zentren mit schwarzem "x"
    for (x, y) in duplicates:
        ax.scatter(x, y, marker="x", c="black", s=100, linewidth=1.2, label=None)

    # --- Deutsche Beschriftungen ---
    ax.set_xlabel("Anzahl Fahrzeuge")
    ax.set_ylabel("Fahrtkosten")
    ax.set_title(f"{problem_name} – Ergebnisse nach Zeit-Schwelle")
    ax.grid(True, alpha=0.3)

    ax.legend(loc="best")

    plt.tight_layout()
    outpath = os.path.join(outdir, f"{problem_name}_thresholds_scatter.pdf")
    plt.savefig(outpath)
    plt.close()

    print(f"[DONE] Plot gespeichert unter {outpath}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Aufruf: python plot_thresholds.py <json_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    problem_name = os.path.splitext(os.path.basename(filepath))[0]
    results = load_results(filepath)
    plot_thresholds(results, problem_name, outdir="plots")

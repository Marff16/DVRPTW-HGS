import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Seaborn Style & Palette
sns.set_style("whitegrid")
palette = [
    "#004E9F",  # UBblue
    "#FCBA00",  # UByellow
    "#909085",  # UBgrey1
    "#2ca02c",  # Grün
    "#17becf",  # Türkis
]
sns.set_palette(palette)


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def rank_results(results):
    """Sortiere nach num_vehicles, dann cost."""
    def safe_val(x):
        return float("inf") if x is None else x
    return sorted(
        results,
        key=lambda r: (
            safe_val(r["final_solution"].get("num_vehicles")),
            safe_val(r["final_solution"].get("cost")),
        ),
    )


def plot_top5(results, problem_name, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)

    # ---- Top-5 auswählen ----
    ranked = rank_results(results)
    top5 = ranked[:5]

    # Extrahiere Daten
    xs = [r["final_solution"]["num_vehicles"] for r in top5]
    ys = [r["final_solution"]["cost"] for r in top5]
    delays = [r["final_solution"]["accumulated_delays"] for r in top5]
    labels = [
        rf"$\tau_{{time}}={r['parameters']['tightness_threshold']}, "
        rf"\tau_{{cap}}={r['parameters']['capacity_threshold']}$"
        for r in top5
    ]
    colors = palette[:len(top5)]

    # ---- Scatterplot ----
    fig, ax = plt.subplots(figsize=(8, 6))
    for x, y, col, lab in zip(xs, ys, colors, labels):
        ax.scatter(x, y, s=150, c=col, label=lab,
                   edgecolor="black", linewidth=0.8, alpha=0.9)

    ax.set_xlabel("Number of Vehicles")
    ax.set_ylabel("Solution Cost")
    ax.set_title(f"{problem_name} – Top {len(top5)} Solutions")
    ax.grid(True, alpha=0.3)

    # Achsen-Zoom: enger Bereich um die Top-5 Werte
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    ax.set_xlim(xmin - 1, xmax + 1)
    ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + 0.05 * (ymax - ymin))

    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{problem_name}_top5_scatter.pdf"))
    plt.close()

    # ---- Balkendiagramm (Delays) ----
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(labels, delays, color=colors, edgecolor="black", alpha=0.9)
    ax.set_ylabel("Accumulated Delays")
    ax.set_title(f"{problem_name} – Top {len(top5)} Delays")
    ax.set_xticklabels(labels, rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{problem_name}_top5_delays.pdf"))
    plt.close()

    print(f"[DONE] Plots saved for {problem_name}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_top5.py <json_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    problem_name = os.path.splitext(os.path.basename(filepath))[0]
    results = load_results(filepath)
    plot_top5(results, problem_name, outdir="plots")

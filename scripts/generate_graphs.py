
from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Find our Infinite Edge project folders
PROJECT = Path.home() / "Desktop" / "Edge_AI_Benchmark"
RESULTS = PROJECT / "results"
GRAPHS = PROJECT / "graphs"
GRAPHS.mkdir(parents=True, exist_ok=True)

# Collect measurements from every benchmark CSV
measurements = []

for csv_file in sorted(RESULTS.glob("*.csv")):
    with csv_file.open(newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                prompt_tokens = int(row["n_prompt"])
                generated_tokens = int(row["n_gen"])
                speed = float(row["avg_ts"])
                threads = int(row["n_threads"])

                if prompt_tokens > 0:
                    test = "Prompt processing"
                elif generated_tokens > 0:
                    test = "Text generation"
                else:
                    continue

                measurements.append({
                    "file": csv_file.stem,
                    "test": test,
                    "speed": speed,
                    "threads": threads,
                    "model": Path(row["model_filename"]).stem,
                })
            except (KeyError, ValueError, TypeError):
                print(f"Skipping invalid row in {csv_file.name}")

if not measurements:
    print("No valid benchmark measurements found.")
    raise SystemExit(1)

# Graph 1: All saved benchmark measurements
labels = [
    f"{m['file']}\n{m['test']}\n({m['threads']} threads)"
    for m in measurements
]
speeds = [m["speed"] for m in measurements]

fig, ax = plt.subplots(figsize=(max(10, len(labels) * 2), 6))
bars = ax.bar(range(len(labels)), speeds)

ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Tokens per second (higher is faster)")
ax.set_title("Infinite Edge | Local AI Benchmark Results")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for bar, speed in zip(bars, speeds):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{speed:,.1f}",
        ha="center",
        va="bottom",
    )

fig.tight_layout()
output = GRAPHS / "benchmark_overview.png"
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)

# Graph 2: Compare CPU thread counts
thread_data = [
    m for m in measurements if m["test"] == "Text generation"
]

if thread_data:
    fig, ax = plt.subplots(figsize=(9, 5))

    models = sorted(set(m["model"] for m in thread_data))
    for model in models:
        points = [
            m for m in thread_data if m["model"] == model
        ]
        points.sort(key=lambda m: m["threads"])
        ax.plot(
            [m["threads"] for m in points],
            [m["speed"] for m in points],
            marker="o",
            label=model,
        )

    ax.set_xlabel("CPU threads")
    ax.set_ylabel("Generated tokens per second")
    ax.set_title("Infinite Edge | CPU Thread Scaling")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()

    output = GRAPHS / "cpu_thread_scaling.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

print(f"Loaded {len(measurements)} measurements.")
print("Graphs saved in:", GRAPHS)
print("Created: benchmark_overview.png")
if thread_data:
    print("Created: cpu_thread_scaling.png")

from pathlib import Path
import csv
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path.home() / "Desktop" / "Edge_AI_Benchmark"
RESULTS = BASE / "results"
GRAPHS = BASE / "graphs"
GRAPHS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def load(filename):
    path = RESULTS / filename
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No data in {filename}")
    return rows

def metric(rows, kind):
    key = "n_prompt" if kind == "prompt" else "n_gen"
    matches = [r for r in rows if int(r[key]) > 0]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} result, found {len(matches)}")
    return float(matches[0]["avg_ts"])

def save(fig, name):
    fig.tight_layout(pad=2)
    fig.savefig(GRAPHS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Created:", name)

models = [
    ("135M", "mac_smollm2_135m"),
    ("360M", "mac_smollm2_360m"),
    ("1.1B", "mac_tinyllama_1_1b"),
    ("3B", "mac_qwen2_5_3b"),
]

cpu_prompt, cpu_gen = [], []
gpu_prompt, gpu_gen = [], []

for label, prefix in models:
    cpu = load(prefix + "_t4.csv")
    gpu = load(prefix + "_gpu.csv")

    assert all(int(r["n_gpu_layers"]) == 0 for r in cpu)
    assert all(int(r["n_gpu_layers"]) == 99 for r in gpu)

    cpu_prompt.append(metric(cpu, "prompt"))
    cpu_gen.append(metric(cpu, "generation"))
    gpu_prompt.append(metric(gpu, "prompt"))
    gpu_gen.append(metric(gpu, "generation"))

labels = [m[0] for m in models]
x = np.arange(len(labels))

# GRAPH 1: Model size vs CPU generation speed
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, cpu_gen, color="#2457A7", width=0.55)
ax.bar_label(bars, fmt="%.1f", padding=4)
ax.set_ylim(0, max(cpu_gen) * 1.2)
ax.set_ylabel("Generated tokens per second")
ax.set_xlabel("Model size")
ax.set_title("Model Size vs. CPU Generation Speed")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
save(fig, "mac_model_size.png")

# GRAPH 2: CPU vs GPU, separate prompt and generation panels
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, cpu, gpu, title in [
    (axes[0], cpu_prompt, gpu_prompt, "Prompt Processing"),
    (axes[1], cpu_gen, gpu_gen, "Text Generation"),
]:
    a = ax.bar(x - 0.18, cpu, 0.36, label="CPU only", color="#2457A7")
    b = ax.bar(x + 0.18, gpu, 0.36, label="GPU requested", color="#E08B35")
    ax.bar_label(a, fmt="%.0f", padding=3, fontsize=9)
    ax.bar_label(b, fmt="%.0f", padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(cpu + gpu) * 1.25)
    ax.set_title(title)
    ax.set_ylabel("Tokens per second")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)
fig.suptitle("CPU vs. GPU-Requested Inference — Apple M4", fontsize=17)
save(fig, "mac_cpu_vs_gpu.png")

# GRAPH 3: Only the actual 135M thread-scaling experiment
rows = load("mac_smollm2_135m_thread_scaling.csv")
thread_points = sorted(
    [(int(r["n_threads"]), float(r["avg_ts"]))
     for r in rows if int(r["n_gen"]) > 0]
)
threads = [p[0] for p in thread_points]
speeds = [p[1] for p in thread_points]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(threads, speeds, marker="o", linewidth=2.5, color="#2457A7")
for t, s in thread_points:
    ax.annotate(f"{s:.1f}", (t, s), xytext=(0, 10),
                textcoords="offset points", ha="center")
ax.set_ylim(0, max(speeds) * 1.2)
ax.set_xticks(threads)
ax.set_xlabel("Number of CPU threads")
ax.set_ylabel("Generated tokens per second")
ax.set_title("SmolLM2-135M — CPU Thread Scaling")
ax.grid(alpha=0.2)
save(fig, "mac_thread_scaling_clean.png")

# GRAPH 4: Q4 versus Q8, same 360M model
q4 = load("mac_smollm2_360m_t4.csv")
q8 = load("mac_smollm2_360m_q8_cpu.csv")

q4_values = [metric(q4, "prompt"), metric(q4, "generation")]
q8_values = [metric(q8, "prompt"), metric(q8, "generation")]

fig, ax = plt.subplots(figsize=(9, 5))
xx = np.arange(2)
a = ax.bar(xx - 0.18, q4_values, 0.36, label="Q4_K_M", color="#2457A7")
b = ax.bar(xx + 0.18, q8_values, 0.36, label="Q8_0", color="#E08B35")
ax.bar_label(a, fmt="%.1f", padding=3)
ax.bar_label(b, fmt="%.1f", padding=3)
ax.set_xticks(xx, ["Prompt processing", "Text generation"])
ax.set_ylim(0, max(q4_values + q8_values) * 1.2)
ax.set_ylabel("Tokens per second")
ax.set_title("SmolLM2-360M — Q4 vs. Q8 Performance")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
save(fig, "mac_quantization.png")

# GRAPH 5: Model file size versus peak process memory
def peak_mb(filename):
    text = (RESULTS / filename).read_text()
    match = re.search(r"(\d+)\s+maximum resident set size", text)
    if not match:
        raise ValueError(f"Memory measurement missing: {filename}")
    return int(match.group(1)) / 1_000_000

file_sizes = [
    int(q4[0]["model_size"]) / 1_000_000,
    int(q8[0]["model_size"]) / 1_000_000,
]
peak_sizes = [
    peak_mb("mac_360m_q4_memory.log"),
    peak_mb("mac_360m_q8_memory.log"),
]

fig, ax = plt.subplots(figsize=(9, 5))
xx = np.arange(2)
a = ax.bar(xx - 0.18, file_sizes, 0.36,
           label="Model file size", color="#2457A7")
b = ax.bar(xx + 0.18, peak_sizes, 0.36,
           label="Peak process memory", color="#E08B35")
ax.bar_label(a, fmt="%.1f", padding=3)
ax.bar_label(b, fmt="%.1f", padding=3)
ax.set_xticks(xx, ["Q4_K_M", "Q8_0"])
ax.set_ylim(0, max(peak_sizes) * 1.2)
ax.set_ylabel("Megabytes (MB)")
ax.set_title("SmolLM2-360M — Storage vs. Memory")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
save(fig, "mac_memory.png")

print("\nVERIFIED MACBOOK RESULTS")
for i, label in enumerate(labels):
    print(f"{label}: CPU {cpu_gen[i]:.2f}, GPU-requested {gpu_gen[i]:.2f} generated tok/s")
print("Q4 peak memory:", round(peak_sizes[0], 2), "MB")
print("Q8 peak memory:", round(peak_sizes[1], 2), "MB")
print("\nAll five graphs saved to:", GRAPHS)

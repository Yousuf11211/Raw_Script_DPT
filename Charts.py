
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterSciNotation
from pathlib import Path

# Original BCCC-CSE-CIC-IDS2018 class counts
# These are BEFORE sampling or downsampling.
class_counts = {
    "Benign": 43_092_133,
    "DoS_SlowHTTP": 105_550,
    "DDoS_HOIC": 2_164_586,
    "DoS_HULK": 1_824_450,
    "SQL_Injection": 106,
    "DoS_Golden_Eye": 29_485,
    "DoS_Slowloris": 8_269,
    "Infiltration": 5,
    "Bot": 286_099,
    "Brute_Force_XSS": 232,
    "DDoS_LOIC_HTTP": 289_527,
    "Brute_Force_SSH": 188_444,
    "Brute_Force_FTP": 193_360,
    "Brute_Force_Web": 536,
}

# Sort classes by original observation count
sorted_data = sorted(
    class_counts.items(),
    key=lambda item: item[1],
    reverse=True
)

labels = [item[0] for item in sorted_data]
counts = [item[1] for item in sorted_data]

# Configure thesis-style fonts
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "savefig.dpi": 300,
})

# Create figure
fig, ax = plt.subplots(figsize=(11, 7.5))

bars = ax.barh(
    labels,
    counts,
    color="#214E82",
    height=0.65
)

# Put largest class at the top
ax.invert_yaxis()

# Logarithmic scale for highly imbalanced data
ax.set_xscale("log")
ax.set_xlim(1, max(counts) * 4)

ax.xaxis.set_major_locator(
    LogLocator(base=10.0)
)
ax.xaxis.set_major_formatter(
    LogFormatterSciNotation(base=10.0)
)

# Add exact counts beside each bar
for bar, count in zip(bars, counts):
    ax.text(
        count * 1.15,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,}",
        va="center",
        ha="left",
        fontsize=10,
        color="black"
    )

# Axis label
ax.set_xlabel("Number of Network Flows (Logarithmic Scale)")
ax.set_ylabel("Traffic Class")

# Subtle vertical gridlines
ax.grid(
    axis="x",
    which="major",
    linestyle="--",
    linewidth=0.5,
    alpha=0.4
)
ax.set_axisbelow(True)

# Remove unnecessary chart borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Keep enough room for class names and data labels
fig.subplots_adjust(
    left=0.24,
    right=0.94,
    top=0.97,
    bottom=0.12
)

# Save output files
output_dir = Path("thesis_figures")
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "Figure_2_2_Original_Class_Distribution.png"
svg_path = output_dir / "Figure_2_2_Original_Class_Distribution.svg"

fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    svg_path,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print(f"PNG saved: {png_path.resolve()}")
print(f"SVG saved: {svg_path.resolve()}")

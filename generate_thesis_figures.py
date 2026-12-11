import os
import math
import matplotlib
matplotlib.use('Agg')  # Fast headless rendering without GUI overhead
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# 0. IEEE/ETH PUBLICATION TYPOGRAPHY & DIRECTORY SETUP
# ==============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Liberation Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10.5,
    'axes.labelsize': 11,
    'axes.titlesize': 11.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 8.8,
    'axes.linewidth': 0.85,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

BASE_DIR = os.path.join("results", "thesis_experiments")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
POWER_DIR = os.path.join("my work", "DATASET 2", "national")
FIG_DIR = os.path.join("results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def save_fig(fig, stem: str) -> None:
    """Save 300-DPI PNG and vector PDF into results/figures/."""
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] {stem} (.png + .pdf -> {FIG_DIR})", flush=True)


def clean_str_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and string columns without dtype warnings."""
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df


def pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    """Resolve column names cleanly across minor header variations."""
    norm = {" ".join(str(c).split()).lower(): c for c in df.columns}
    for cand in candidates:
        key = " ".join(cand.split()).lower()
        if key in norm:
            return norm[key]
    if required:
        raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")
    return None


# ==============================================================================
# CHAPTER 1 SCHEMATIC (FIGURE 1.1): HARD VS. SOFT CONSTRAINED CLUSTERING
# ==============================================================================
def plot_intro_schematic() -> None:
    """High-legibility 3-panel schematic comparing Unconstrained, Hard, and Soft PCCC."""
    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 5.2),
        gridspec_kw={"wspace": 0.08}
    )

    def y_boundary(x_val: float) -> float:
        return 0.36 + 0.22 * x_val

    c1_pts = np.array([
        [0.24, 0.63],  # 0: node i
        [0.37, 0.73],  # 1: node j
        [0.47, 0.61],  # 2: node m
        [0.12, 0.69],
        [0.19, 0.81],
        [0.31, 0.84],
        [0.44, 0.89],
        [0.15, 0.55],
        [0.29, 0.50],
        [0.54, 0.77],
        [0.64, 0.68],
    ])

    c2_pts = np.array([
        [0.48, 0.32],  # 0: node p
        [0.61, 0.21],  # 1: node q
        [0.33, 0.34],
        [0.42, 0.20],
        [0.56, 0.39],
        [0.68, 0.43],
        [0.78, 0.50],
        [0.75, 0.31],
        [0.86, 0.38],
        [0.84, 0.19],
    ])

    all_pts = np.vstack([c1_pts, c2_pts])

    c_blue = "#1f77b4"
    c_orange = "#d95f02"
    c_green = "#1b9e77"
    c_magenta = "#c51b8a"
    c_slate = "#2b3a4a"

    # --------------------------------------------------------------------------
    # PANEL (a): Unconstrained k-Means (p_c = 0%)
    # --------------------------------------------------------------------------
    ax = axes[0]
    ax.axvspan(0.0, 0.50, facecolor="#e8f2fa", zorder=0)
    ax.axvspan(0.50, 1.0, facecolor="#fdf0e6", zorder=0)

    ax.axvline(0.50, color=c_slate, linestyle="--", linewidth=2.2, zorder=2)
    xs = np.array([0.04, 0.96])
    ax.plot(xs, y_boundary(xs), color="#666666", linestyle=":", linewidth=1.6, zorder=1)

    left_mask = all_pts[:, 0] < 0.50
    ax.scatter(
        all_pts[left_mask, 0], all_pts[left_mask, 1],
        s=125, marker="o", facecolor=c_blue, edgecolor="white", linewidth=1.4, zorder=4
    )
    ax.scatter(
        all_pts[~left_mask, 0], all_pts[~left_mask, 1],
        s=115, marker="s", facecolor=c_orange, edgecolor="white", linewidth=1.4, zorder=4
    )

    c1_mean = all_pts[left_mask].mean(axis=0)
    c2_mean = all_pts[~left_mask].mean(axis=0)
    ax.scatter([c1_mean[0]], [c1_mean[1]], s=340, marker="*",
               facecolor=c_blue, edgecolor="black", linewidth=1.3, zorder=6)
    ax.scatter([c2_mean[0]], [c2_mean[1]], s=340, marker="*",
               facecolor=c_orange, edgecolor="black", linewidth=1.3, zorder=6)
    ax.text(c1_mean[0] - 0.02, c1_mean[1] - 0.08, r"$\mathbf{c}_1$",
            fontsize=13.5, fontweight="bold", color=c_blue, ha="center", zorder=7)
    ax.text(c2_mean[0] + 0.03, c2_mean[1] - 0.08, r"$\mathbf{c}_2$",
            fontsize=13.5, fontweight="bold", color=c_orange, ha="center", zorder=7)

    ax.text(
        0.04, 0.95,
        "Voronoi boundary ignores\nlatent domain structure",
        transform=ax.transAxes, ha="left", va="top", fontsize=10.5, color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#99a8b8", lw=1.2, alpha=0.95),
        zorder=8
    )
    ax.set_title(r"(a) Unconstrained $k$-Means ($p_c = 0\%$)", fontsize=12.8, fontweight="bold", pad=10)
    ax.text(0.5, -0.055, "Low ARI; purely isotropic compactness",
            transform=ax.transAxes, ha="center", va="top", fontsize=11.0, style="italic", color="#333333")

    # --------------------------------------------------------------------------
    # PANEL (b): Hard Constraints Under Noise
    # --------------------------------------------------------------------------
    ax = axes[1]
    ax.set_facecolor("#f7f7f7")

    ax.scatter(c1_pts[3:, 0], c1_pts[3:, 1], s=105, marker="o",
               facecolor="#c2c7ce", edgecolor="white", linewidth=1.1, zorder=2)
    ax.scatter(c2_pts[2:, 0], c2_pts[2:, 1], s=100, marker="s",
               facecolor="#c2c7ce", edgecolor="white", linewidth=1.1, zorder=2)

    pt_i, pt_j, pt_m = c1_pts[0], c1_pts[1], c1_pts[2]
    pt_p, pt_q = c2_pts[0], c2_pts[1]

    ax.plot([pt_i[0], pt_j[0]], [pt_i[1], pt_j[1]], color=c_green, lw=2.8, zorder=3)
    ax.plot([pt_j[0], pt_m[0]], [pt_j[1], pt_m[1]], color=c_green, lw=2.8, zorder=3)
    ax.plot([pt_i[0], pt_m[0]], [pt_i[1], pt_m[1]], color=c_orange, ls="--", lw=3.0, zorder=3)
    ax.plot([pt_m[0], pt_p[0]], [pt_m[1], pt_p[1]], color=c_magenta, ls="--", lw=2.5, zorder=3)
    ax.plot([pt_p[0], pt_q[0]], [pt_p[1], pt_q[1]], color=c_green, lw=2.8, zorder=3)

    ax.scatter([pt_i[0], pt_j[0], pt_m[0]], [pt_i[1], pt_j[1], pt_m[1]],
               s=145, marker="o", facecolor="#1f354d", edgecolor="white", linewidth=1.5, zorder=5)
    ax.scatter([pt_p[0], pt_q[0]], [pt_p[1], pt_q[1]],
               s=135, marker="s", facecolor="#1f354d", edgecolor="white", linewidth=1.5, zorder=5)

    ax.text(pt_i[0] - 0.045, pt_i[1] - 0.01, r"$i$", fontsize=13.0, fontweight="bold", color="#111111", ha="right", va="center")
    ax.text(pt_j[0], pt_j[1] + 0.045, r"$j$", fontsize=13.0, fontweight="bold", color="#111111", ha="center", va="bottom")
    ax.text(pt_m[0] + 0.045, pt_m[1], r"$m$", fontsize=13.0, fontweight="bold", color="#111111", ha="left", va="center")

    ax.text(0.26, 0.71, "ML", fontsize=11.0, fontweight="bold", color=c_green, ha="center")
    ax.text(0.47, 0.70, "ML", fontsize=11.0, fontweight="bold", color=c_green, ha="center")
    ax.text(0.34, 0.54, "Noisy CL", fontsize=11.2, fontweight="bold", color=c_orange, ha="center")
    ax.text(0.52, 0.46, "CL", fontsize=11.0, fontweight="bold", color=c_magenta, ha="left")

    ax.text(
        0.50, 0.955,
        "Contradiction Cycle: $i \\sim j \\sim m \\not\\sim i$\n"
        "$\\Longrightarrow$ MILP Infeasible ($\\mathcal{F} = \\emptyset$)",
        transform=ax.transAxes, ha="center", va="top", fontsize=10.5,
        color="#8c2d04", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5eb", edgecolor=c_orange, lw=1.5),
        zorder=8
    )
    ax.set_title("(b) Hard Constraints Under Noise", fontsize=12.8, fontweight="bold", pad=10)
    ax.text(0.5, -0.055, "Zero feasible partitions returned",
            transform=ax.transAxes, ha="center", va="top", fontsize=11.0, style="italic", color="#b2182b")

    # --------------------------------------------------------------------------
    # PANEL (c): Confidence-Weighted Soft PCCC
    # --------------------------------------------------------------------------
    ax = axes[2]
    xs_fill = np.linspace(0.0, 1.0, 100)
    ax.fill_between(xs_fill, y_boundary(xs_fill), 1.0, facecolor="#e8f2fa", zorder=0)
    ax.fill_between(xs_fill, 0.0, y_boundary(xs_fill), facecolor="#fdf0e6", zorder=0)
    ax.plot(xs_fill, y_boundary(xs_fill), color=c_slate, linewidth=2.3, zorder=2)

    ax.scatter(c1_pts[:, 0], c1_pts[:, 1], s=125, marker="o",
               facecolor=c_blue, edgecolor="white", linewidth=1.4, zorder=4)
    ax.scatter(c2_pts[:, 0], c2_pts[:, 1], s=115, marker="s",
               facecolor=c_orange, edgecolor="white", linewidth=1.4, zorder=4)

    c1_true = c1_pts.mean(axis=0)
    c2_true = c2_pts.mean(axis=0)
    ax.scatter([c1_true[0]], [c1_true[1]], s=340, marker="*",
               facecolor=c_blue, edgecolor="black", linewidth=1.3, zorder=6)
    ax.scatter([c2_true[0]], [c2_true[1]], s=340, marker="*",
               facecolor=c_orange, edgecolor="black", linewidth=1.3, zorder=6)

    ax.plot([pt_i[0], pt_j[0]], [pt_i[1], pt_j[1]], color=c_green, lw=2.8, zorder=3)
    ax.plot([pt_j[0], pt_m[0]], [pt_j[1], pt_m[1]], color=c_green, lw=2.8, zorder=3)
    ax.plot([pt_m[0], pt_p[0]], [pt_m[1], pt_p[1]], color=c_magenta, ls="--", lw=2.5, zorder=3)

    ax.plot([pt_i[0], pt_m[0]], [pt_i[1], pt_m[1]], color=c_orange, ls=":", lw=2.8, zorder=5)
    mid_im = 0.5 * (pt_i + pt_m)
    ax.scatter([mid_im[0]], [mid_im[1]], s=150, marker="X",
               facecolor="white", edgecolor=c_orange, linewidth=2.2, zorder=7)

    ax.text(0.39, 0.78, r"$w_{ij}^{\mathrm{ML}} = 0.94$",
            fontsize=10.8, fontweight="bold", color=c_green, ha="center", zorder=8)
    ax.text(0.51, 0.44, r"$w_{mp}^{\mathrm{CL}} = 0.88$",
            fontsize=10.8, fontweight="bold", color=c_magenta, ha="left", zorder=8)

    ax.annotate(
        "Relaxed ($v_{im} = 1$)\n$w_{im}^{\\mathrm{CL}} = 0.12$ (low cost)",
        xy=(mid_im[0] - 0.01, mid_im[1] - 0.015),
        xytext=(0.04, 0.21),
        ha="left", va="center", fontsize=10.2, fontweight="bold", color="#8c2d04",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff5eb", edgecolor=c_orange, lw=1.4),
        arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.22",
                        color=c_orange, lw=2.0, mutation_scale=13),
        zorder=9
    )

    ax.text(
        0.50, 0.955,
        r"Penalty $P w_{ij}$ isolates noise",
        transform=ax.transAxes, ha="center", va="top", fontsize=10.8,
        color="#005a32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#edf8e9", edgecolor=c_green, lw=1.5),
        zorder=8
    )
    ax.set_title("(c) Confidence-Weighted Soft PCCC", fontsize=12.8, fontweight="bold", pad=10)
    ax.text(0.5, -0.055, "100% feasible; true partition recovered",
            transform=ax.transAxes, ha="center", va="top", fontsize=11.0, style="italic", color="#006d2c")

    for a in axes:
        a.set_xlim(0.0, 1.0)
        a.set_ylim(0.0, 1.0)
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_edgecolor("#7a869a")
            spine.set_linewidth(1.2)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=c_blue,
               markeredgecolor="white", markersize=10, label="Cluster 1 Instance"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c_orange,
               markeredgecolor="white", markersize=9.5, label="Cluster 2 Instance"),
        Line2D([0], [0], color=c_green, lw=2.8,
               label=r"Must-Link ($\mathcal{E}_{\mathrm{HML}} / \mathcal{E}_{\mathrm{SML}}$)"),
        Line2D([0], [0], color=c_magenta, lw=2.5, ls="--",
               label=r"Cannot-Link ($\mathcal{E}_{\mathrm{HCL}} / \mathcal{E}_{\mathrm{SCL}}$)"),
        Line2D([0], [0], color=c_orange, lw=2.6, ls=":", marker="X",
               markerfacecolor="white", markeredgecolor=c_orange, markersize=9.5,
               label="Slack-Relaxed Edge"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=5, frameon=True, facecolor="white", edgecolor="#b0bec5",
        framealpha=0.98, fontsize=10.8, columnspacing=1.2, handletextpad=0.5
    )

    save_fig(fig, "fig1_1_intro_schematic")


# ==============================================================================
# METHODOLOGY SCHEMATICS (SECTION 3.5.2): CLIQUE VS. CASCADE-STAR TOPOLOGIES
# ==============================================================================
def plot_clique_topology() -> None:
    """Minimalist Complete-Clique event constraint graph (m_e = 5, unit weights)."""
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.set_aspect("equal")
    ax.axis("off")

    hull = mpatches.FancyBboxPatch(
        (-1.45, -1.35), 2.90, 2.65,
        boxstyle="round,pad=0.06,rounding_size=0.28",
        facecolor="#f4f8fc", edgecolor="#8ab4d8", linestyle="--", linewidth=1.2, zorder=0
    )
    ax.add_patch(hull)

    m_e = 5
    angles = np.deg2rad([90, 18, -54, -126, 162])
    R = 0.88
    coords = [(R * np.cos(a), R * np.sin(a) - 0.05) for a in angles]

    for idx_a in range(m_e):
        for idx_b in range(idx_a + 1, m_e):
            x1, y1 = coords[idx_a]
            x2, y2 = coords[idx_b]
            ax.plot([x1, x2], [y1, y2], color="#1f77b4", linewidth=1.8, alpha=0.85, zorder=1)

    ax.text(
        0.58, 0.68, r"$w_{ij}^{\mathrm{ML}} = 1$",
        ha="left", va="center", fontsize=10.5, fontweight="bold", color="#0d3b66"
    )

    for idx, (x, y) in enumerate(coords):
        ax.scatter([x], [y], s=420, facecolor="#1f77b4", edgecolor="white", linewidth=1.8, zorder=3)
        ax.text(
            x, y, rf"$i_{idx}$",
            ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=4
        )

    ax.set_xlim(-1.60, 1.60)
    ax.set_ylim(-1.50, 1.48)
    ax.set_title(r"Complete-Clique Topology ($m_e = 5$)", fontweight="bold", pad=8)
    save_fig(fig, "fig_clique_topology")


def plot_star_topology() -> None:
    """Minimalist Initiator-Rooted Cascade-Star event constraint graph (m_e = 5, unit weights)."""
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.set_aspect("equal")
    ax.axis("off")

    hull = mpatches.FancyBboxPatch(
        (-1.45, -1.35), 2.90, 2.65,
        boxstyle="round,pad=0.06,rounding_size=0.28",
        facecolor="#f5fbf6", edgecolor="#8cc69c", linestyle="--", linewidth=1.2, zorder=0
    )
    ax.add_patch(hull)

    hub_coord = (0.0, 0.68)
    spoke_coords = [
        (-0.98, 0.02),
        (-0.40, -0.52),
        (0.40, -0.52),
        (0.98, 0.02),
    ]

    for idx_a in range(len(spoke_coords)):
        for idx_b in range(idx_a + 1, len(spoke_coords)):
            x1, y1 = spoke_coords[idx_a]
            x2, y2 = spoke_coords[idx_b]
            ax.plot([x1, x2], [y1, y2], color="#b0b0b0", linestyle=":", linewidth=1.2, alpha=0.85, zorder=1)

    for sx, sy in spoke_coords:
        ax.annotate(
            "",
            xy=(sx, sy), xytext=hub_coord,
            arrowprops=dict(
                arrowstyle="-|>", color="#2ca02c", lw=2.0,
                shrinkA=15, shrinkB=15, mutation_scale=13
            ),
            zorder=2
        )

    ax.scatter(
        [hub_coord[0]], [hub_coord[1]], s=480, marker="D",
        facecolor="#d95f02", edgecolor="white", linewidth=1.8, zorder=4
    )
    ax.text(
        hub_coord[0], hub_coord[1], r"$r_e$",
        ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=5
    )

    for idx_s, (sx, sy) in enumerate(spoke_coords, start=1):
        ax.scatter([sx], [sy], s=400, facecolor="#2ca02c", edgecolor="white", linewidth=1.8, zorder=3)
        ax.text(
            sx, sy, rf"$i_{idx_s}$",
            ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=4
        )

    legend_handles = [
        Line2D([0], [0], color="#2ca02c", lw=2.0, marker=">", markersize=5,
               label=r"Active link ($w_{r_e j}^{\mathrm{ML}} = 1$)"),
        Line2D([0], [0], color="#b0b0b0", lw=1.2, ls=":",
               label=r"Omitted link ($w = 0$)"),
    ]
    ax.legend(
        handles=legend_handles, loc="center", bbox_to_anchor=(0.5, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#8cc69c",
        framealpha=0.95, fontsize=8.5, columnspacing=1.2, handletextpad=0.6
    )

    ax.set_xlim(-1.60, 1.60)
    ax.set_ylim(-1.50, 1.48)
    ax.set_title(r"Cascade-Star Topology ($m_e = 5$)", fontweight="bold", pad=8)
    save_fig(fig, "fig_star_topology")


plot_intro_schematic()
plot_clique_topology()
plot_star_topology()


# ==============================================================================
# PART I: UCI APPENDICITIS BENCHMARK FIGURES (FIGURES 1 - 8)
# ==============================================================================
df_det = clean_str_cols(pd.read_csv(os.path.join(BASE_DIR, "noise_experiment_detailed_runs.csv")))

num_cols = [
    'Noise_Lower_Bound_l', 'pc', 'Seed', 'Total_Pairs',
    'Injected_False_Pairs', 'Feasible', 'Inertia', 'ARI',
    'Silhouette', 'Violated_Pairs', 'Runtime_s'
]
for col in num_cols:
    df_det[col] = pd.to_numeric(df_det[col], errors='coerce')

df_base = clean_str_cols(pd.read_csv(os.path.join(BASE_DIR, "no_constraints_baseline_runs.csv")))
df_s24 = clean_str_cols(pd.read_csv(os.path.join(BASE_DIR, "seed24_worked_example.csv")))

base_ari = df_base['ARI'].mean()
base_inertia = df_base['Inertia'].mean()
base_sil = df_base['Silhouette'].mean()
base_rt = df_base['Runtime_s'].mean()

soft_df = df_det[df_det['Setting'] == 'Soft Constraints (Confidence-Weighted)'].copy()
hard_df = df_det[df_det['Setting'] == 'Hard Constraints (Noisy)'].copy()

# Pair Soft and Hard strictly on (Noise_Lower_Bound_l, pc, Seed) for apples-to-apples ARI comparison
merge_keys = ['Noise_Lower_Bound_l', 'pc', 'Seed']
paired_df = pd.merge(
    soft_df[merge_keys + ['Feasible', 'ARI', 'Inertia', 'Silhouette', 'Violated_Pairs', 'Runtime_s']],
    hard_df[merge_keys + ['Feasible', 'ARI', 'Inertia', 'Silhouette', 'Violated_Pairs', 'Runtime_s']],
    on=merge_keys,
    suffixes=('_soft', '_hard')
)
matched_df = paired_df[(paired_df['Feasible_soft'] == 1) & (paired_df['Feasible_hard'] == 1)].copy()

pcs = [0.05, 0.10, 0.15, 0.20]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
markers = ['o', 's', '^', 'D']


# ------------------------------------------------------------------------------
# FIGURE 1: Matched-Feasible ARI Comparison & Full-Matrix Soft Recovery
# ------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)

for idx, pc_val in enumerate([0.05, 0.10]):
    sub_m = (
        matched_df[matched_df['pc'] == pc_val]
        .groupby('Noise_Lower_Bound_l')[['ARI_soft', 'ARI_hard']]
        .agg(['mean', 'std'])
        .reset_index()
    )
    ax1.errorbar(
        sub_m['Noise_Lower_Bound_l'], sub_m[('ARI_soft', 'mean')],
        yerr=sub_m[('ARI_soft', 'std')].fillna(0.0),
        fmt=f'-{markers[idx]}', color=colors[idx], linewidth=1.8,
        markersize=5.8, capsize=3, elinewidth=0.9,
        label=rf'Soft PCCC ($p_c={int(pc_val*100)}\%$, matched)'
    )
    ax1.errorbar(
        sub_m['Noise_Lower_Bound_l'], sub_m[('ARI_hard', 'mean')],
        yerr=sub_m[('ARI_hard', 'std')].fillna(0.0),
        fmt=f'--{markers[idx]}', fillstyle='none', color=colors[idx], linewidth=1.4,
        markersize=5.8, capsize=3, elinewidth=0.9, alpha=0.9,
        label=rf'Hard PCCC ($p_c={int(pc_val*100)}\%$, matched)'
    )

ax1.axhline(
    base_ari, color='#d62728', linestyle=':', linewidth=1.5,
    label=rf'Unconstrained ($p_c=0\%$, $\mathrm{{ARI}}={base_ari:.3f}$)'
)
ax1.set_xlabel(r'Confidence Distribution Lower Bound, $l$')
ax1.set_ylabel(r'Adjusted Rand Index ($\mathrm{ARI}$)')
ax1.set_title(r'(a) Matched-Feasible Runs Only ($p_c \in \{5\%, 10\%\}$)', fontweight='bold')
ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax1.set_ylim(-0.05, 1.08)
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='upper left', ncol=1, frameon=True, framealpha=0.92, fontsize=8.0)

for idx, pc_val in enumerate(pcs):
    sub_s = (
        soft_df[soft_df['pc'] == pc_val]
        .groupby('Noise_Lower_Bound_l')['ARI']
        .agg(['mean', 'std'])
        .reset_index()
    )
    suffix = " [Hard Infeas. for $l\\leq 0.9$]" if pc_val >= 0.15 else ""
    ax2.errorbar(
        sub_s['Noise_Lower_Bound_l'], sub_s['mean'],
        yerr=sub_s['std'].fillna(0.0),
        fmt=f'-{markers[idx]}', color=colors[idx], linewidth=1.8,
        markersize=5.8, capsize=3, elinewidth=0.9,
        label=rf'Soft PCCC ($p_c={int(pc_val*100)}\%$){suffix}'
    )

ax2.axhline(
    base_ari, color='#d62728', linestyle=':', linewidth=1.5,
    label=rf'Unconstrained ($p_c=0\%$, $\mathrm{{ARI}}={base_ari:.3f}$)'
)
ax2.set_xlabel(r'Confidence Distribution Lower Bound, $l$')
ax2.set_title(r'(b) Soft PCCC Full Matrix ($100\%$ Feasible Across All $p_c$)', fontweight='bold')
ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(loc='upper left', ncol=1, frameon=True, framealpha=0.92, fontsize=7.9)

plt.tight_layout()
save_fig(fig, 'fig1_partition_recovery_ari')


# ------------------------------------------------------------------------------
# FIGURE 2: MILP Feasibility & Matched-Run Accuracy Difference (Delta ARI)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
piv_soft_all = soft_df.pivot_table(index='pc', columns='Noise_Lower_Bound_l', values='ARI', aggfunc='mean')
piv_feas_cnt = hard_df.pivot_table(index='pc', columns='Noise_Lower_Bound_l', values='Feasible', aggfunc='sum')
piv_tot_cnt = hard_df.pivot_table(index='pc', columns='Noise_Lower_Bound_l', values='Feasible', aggfunc='count')

paired_df['delta_ari_matched'] = paired_df['ARI_soft'] - paired_df['ARI_hard']
piv_delta_matched = (
    paired_df[paired_df['Feasible_hard'] == 1]
    .pivot_table(index='pc', columns='Noise_Lower_Bound_l', values='delta_ari_matched', aggfunc='mean')
    .reindex(index=piv_soft_all.index, columns=piv_soft_all.columns)
)

im = ax.imshow(piv_soft_all.values, cmap='YlGnBu', aspect='auto', vmin=0.15, vmax=1.0)
ax.set_xticks(np.arange(piv_soft_all.shape[1]))
ax.set_yticks(np.arange(piv_soft_all.shape[0]))
ax.set_xticklabels([f"{c:.1f}" for c in piv_soft_all.columns])
ax.set_yticklabels([f"{int(p*100)}%" for p in piv_soft_all.index])
ax.set_xticks(np.arange(-0.5, piv_soft_all.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, piv_soft_all.shape[0], 1), minor=True)
ax.grid(which='minor', color='white', linestyle='-', linewidth=1.5)
ax.tick_params(which='minor', bottom=False, left=False)

for i in range(piv_soft_all.shape[0]):
    for j in range(piv_soft_all.shape[1]):
        s_val = piv_soft_all.iloc[i, j]
        n_f = int(piv_feas_cnt.iloc[i, j])
        n_t = int(piv_tot_cnt.iloc[i, j])
        txt_color = 'white' if s_val > 0.62 else 'black'
        if n_f == 0:
            label_str = f"{s_val:.3f}\n[0/{n_t} Feas.]"
        else:
            diff = piv_delta_matched.iloc[i, j]
            sign = "+" if diff >= 0 else ""
            label_str = f"{s_val:.3f}\n({sign}{diff:.3f}; {n_f}/{n_t})"
        ax.text(j, i, label_str, ha='center', va='center', color=txt_color, fontsize=8.0)

cbar = plt.colorbar(im, ax=ax, pad=0.02)
cbar.set_label(r'Soft PCCC Mean $\mathrm{ARI}$ (All Runs)')
ax.set_xlabel(r'Confidence Distribution Lower Bound, $l$')
ax.set_ylabel(r'Pairwise Constraint Density, $p_c$')
ax.set_title(r'Soft $\mathrm{ARI}$ & Matched-Run $\Delta\mathrm{ARI}$ ($\mathrm{Soft}-\mathrm{Hard}$, Hard Feas. Count)', fontweight='bold')
plt.tight_layout()
save_fig(fig, 'fig2_feasibility_delta_ari_matrix')


# ------------------------------------------------------------------------------
# FIGURE 3: Hard vs. Soft MILP Feasibility Rate Across Constraint Density pc
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.4))
feas_s = soft_df.groupby('pc')['Feasible'].mean() * 100.0
feas_h = hard_df.groupby('pc')['Feasible'].mean() * 100.0

x_pc = np.arange(len(pcs))
w_bar = 0.34
b1 = ax.bar(x_pc - w_bar / 2, [feas_h.loc[p] for p in pcs], width=w_bar,
            color='#d62728', edgecolor='black', linewidth=0.6, label='Hard PCCC (Noisy)')
b2 = ax.bar(x_pc + w_bar / 2, [feas_s.loc[p] for p in pcs], width=w_bar,
            color='#1f77b4', edgecolor='black', linewidth=0.6, label='Soft PCCC (Confidence-Weighted)')

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.1f}%",
                ha='center', va='bottom', fontsize=8.5)

ax.set_xticks(x_pc)
ax.set_xticklabels([f"{int(p*100)}%" for p in pcs])
ax.set_xlabel(r'Pairwise Constraint Density, $p_c$')
ax.set_ylabel(r'MILP Solver Feasibility Rate ($\%$)')
ax.set_title(r'Combinatorial Feasibility Across Pairwise Constraint Density $p_c$', fontweight='bold')
ax.set_ylim(0, 114)
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.5)
plt.tight_layout()
save_fig(fig, 'fig3_hard_vs_soft_feasibility_rate')


# ------------------------------------------------------------------------------
# FIGURE 4: Geometric Distortion (SSE) vs. Partition Accuracy (ARI)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for idx, pc_val in enumerate(pcs):
    sub_s = soft_df[soft_df['pc'] == pc_val]
    ax.scatter(
        sub_s['Inertia'], sub_s['ARI'], color=colors[idx], marker=markers[idx],
        s=42, alpha=0.86, label=rf'Soft PCCC ($p_c={int(pc_val*100)}\%$)'
    )

sub_h_feas = hard_df[hard_df['Feasible'] == 1]
ax.scatter(
    sub_h_feas['Inertia'], sub_h_feas['ARI'], facecolors='none', edgecolors='black',
    marker='o', s=68, linewidths=1.15,
    label=rf'Hard PCCC (Feasible Subset: {len(sub_h_feas)}/{len(hard_df)} runs)'
)
ax.scatter(
    [base_inertia], [base_ari], color='#d62728', marker='*', s=160, zorder=5,
    label=rf'Unconstrained ($p_c=0\%$, $\mathrm{{SSE}}={base_inertia:.1f}$)'
)

ax.set_xlabel(r'Full-Space Within-Cluster Sum of Squares ($\mathrm{SSE}$)')
ax.set_ylabel(r'Adjusted Rand Index ($\mathrm{ARI}$)')
ax.set_title(r'Geometric Distortion ($\mathrm{SSE}$) vs. Partition Accuracy ($\mathrm{ARI}$)', fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower right', frameon=True, framealpha=0.92, fontsize=8.0)
plt.tight_layout()
save_fig(fig, 'fig4_geometric_distortion_pareto')


# ------------------------------------------------------------------------------
# FIGURE 5: Iterative Supernode Objective Convergence (l = 1.0)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for idx, pc_val in enumerate(pcs):
    for s_idx, seed in enumerate([24, 26, 30]):
        fname = os.path.join(LOGS_DIR, f"table6_sqeuc_cs{pc_val}_seed{seed}.csv")
        if not os.path.exists(fname):
            fname = f"table6_sqeuc_cs{pc_val}_seed{seed}.csv"
        df_iter = pd.read_csv(fname)
        ls = ['-', '--', ':'][s_idx]
        ax.plot(
            df_iter['iteration'], df_iter['ofv_distance'],
            color=colors[idx], linestyle=ls, marker=markers[idx],
            markersize=4.5, linewidth=1.4
        )

legend_elements = [
    Line2D([0], [0], color=colors[i], lw=1.7, marker=markers[i], markersize=5,
           label=rf'$p_c={int(pcs[i]*100)}\%$')
    for i in range(4)
]
legend_elements += [
    Line2D([0], [0], color='gray', lw=1.3, ls='-', label='Seed 24'),
    Line2D([0], [0], color='gray', lw=1.3, ls='--', label='Seed 26'),
    Line2D([0], [0], color='gray', lw=1.3, ls=':', label='Seed 30'),
]
ax.set_xlabel(r'Refinement Iteration, $t$')
ax.set_ylabel(r'Supernode Objective Distance, $\mathrm{OFV}_{\mathrm{dist}}^{(t)}$')
ax.set_title(r'Iterative Supernode Objective Convergence ($l=1.0$)', fontweight='bold')
ax.set_xticks(range(1, 13))
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(handles=legend_elements, loc='upper right', ncol=2, frameon=True, fontsize=8.2)
plt.tight_layout()
save_fig(fig, 'fig5_iterative_convergence')


# ------------------------------------------------------------------------------
# FIGURE 6: Selective Relaxation of Injected False Pairs in Soft PCCC
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.4))
for idx, pc_val in enumerate(pcs):
    sub_s = (
        soft_df[soft_df['pc'] == pc_val]
        .groupby('Noise_Lower_Bound_l')[['Violated_Pairs', 'Injected_False_Pairs']]
        .mean()
        .reset_index()
    )
    ax.plot(
        sub_s['Noise_Lower_Bound_l'], sub_s['Violated_Pairs'],
        f'-{markers[idx]}', color=colors[idx], linewidth=1.7, markersize=5.5,
        label=rf'Relaxed Pairs ($p_c={int(pc_val*100)}\%$)'
    )
    ax.axhline(
        sub_s['Injected_False_Pairs'].mean(), color=colors[idx],
        linestyle=':', linewidth=1.1, alpha=0.7
    )

ax.set_xlabel(r'Confidence Distribution Lower Bound, $l$')
ax.set_ylabel(r'Mean Violated (Relaxed) Soft Pairs')
ax.set_title(r'Selective Constraint Relaxation vs. Confidence Lower Bound $l$', fontweight='bold')
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.92, fontsize=8.2)
plt.tight_layout()
save_fig(fig, 'fig6_selective_constraint_relaxation')


# ------------------------------------------------------------------------------
# FIGURE 7: Solver Wall-Clock Runtime Scaling Across Constraint Density pc
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.4))
rt_soft_data = [soft_df.loc[soft_df['pc'] == p, 'Runtime_s'].dropna().values for p in pcs]
bp = ax.boxplot(
    rt_soft_data, positions=np.arange(len(pcs)), widths=0.42,
    patch_artist=True, showfliers=True,
    medianprops=dict(color='black', linewidth=1.4)
)
for patch, col in zip(bp['boxes'], colors):
    patch.set_facecolor(col)
    patch.set_alpha(0.78)

ax.axhline(
    base_rt, color='#d62728', linestyle='--', linewidth=1.4,
    label=rf'Unconstrained Baseline ({base_rt:.3f} s)'
)
ax.set_xticks(np.arange(len(pcs)))
ax.set_xticklabels([f"{int(p*100)}%" for p in pcs])
ax.set_xlabel(r'Pairwise Constraint Density, $p_c$')
ax.set_ylabel(r'MILP Wall-Clock Runtime ($\mathrm{s}$)')
ax.set_title(r'Soft PCCC Wall-Clock Runtime Scaling Across Density $p_c$', fontweight='bold')
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=8.5)
plt.tight_layout()
save_fig(fig, 'fig7_solver_runtime_scaling')


# ------------------------------------------------------------------------------
# FIGURE 8: Internal Cluster Cohesion (Silhouette) vs. External Accuracy (ARI)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.6))
sc = ax.scatter(
    soft_df['Silhouette'], soft_df['ARI'], c=soft_df['Noise_Lower_Bound_l'],
    cmap='viridis', s=50, edgecolors='black', linewidths=0.45, alpha=0.92
)
ax.scatter(
    [base_sil], [base_ari], color='#d62728', marker='*', s=165, zorder=5,
    label=rf'Unconstrained ($\mathrm{{Sil}}={base_sil:.3f}$, $\mathrm{{ARI}}={base_ari:.3f}$)'
)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label(r'Confidence Distribution Lower Bound, $l$')

ax.set_xlabel(r'Mean Silhouette Coefficient')
ax.set_ylabel(r'Adjusted Rand Index ($\mathrm{ARI}$)')
ax.set_title(r'Internal Cluster Cohesion (Silhouette) vs. External Accuracy ($\mathrm{ARI}$)', fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.5)
plt.tight_layout()
save_fig(fig, 'fig8_silhouette_vs_ari')


# ==============================================================================
# PART II: 2022 TERNA POWER-OUTAGE CASE STUDY FIGURES (FIGURES 9 - 15)
# ==============================================================================
# ------------------------------------------------------------------------------
# FIGURE 9 (fig_lambda_pareto_2022): Pareto Frontier (Delta SSE% vs Satisfaction)
# ------------------------------------------------------------------------------
df_b22 = clean_str_cols(pd.read_csv(os.path.join(POWER_DIR, "step2_log1p_benchmark_2022.csv")))
c_fset = pick_col(df_b22, ["Feature_Set", "feature_set"])
c_scal = pick_col(df_b22, ["Scaler", "scaler"])
c_reg = pick_col(df_b22, ["Regime", "regime"])
c_lam = pick_col(df_b22, ["Lambda", "lambda", "lambda_val"])
c_sse = pick_col(df_b22, ["SSE", "sse", "Inertia", "inertia"], required=False)
c_dsse = pick_col(df_b22, ["Delta_SSE_Pct", "delta_sse_pct"])
c_csat = pick_col(df_b22, ["Clique_Sat_Pct", "clique_sat_pct"])
c_ssat = pick_col(df_b22, ["Star_Sat_Pct", "star_sat_pct"])
c_rt22 = pick_col(df_b22, ["Runtime_s", "runtime_s", "Solve_Time_s"], required=False)

sub_b22 = df_b22[
    df_b22[c_fset].astype(str).str.contains("Log1p_All4", case=False, na=False)
    & df_b22[c_scal].astype(str).str.contains("MinMax", case=False, na=False)
].copy()

for c in [c_lam, c_dsse, c_csat, c_ssat] + ([c_sse] if c_sse else []) + ([c_rt22] if c_rt22 else []):
    sub_b22[c] = pd.to_numeric(sub_b22[c], errors='coerce')

uncon_row = sub_b22[sub_b22[c_reg].str.contains("0_Unconstrained", na=False)].iloc[0]
hard_row = sub_b22[sub_b22[c_reg].str.contains("1a_Hard_ML_Clique", na=False)].iloc[0]
soft_cliq = sub_b22[sub_b22[c_reg].str.contains("2a_Soft_ML_Clique|2a_Soft_Clique", na=False)].sort_values(c_lam)

star_row = sub_b22[
    sub_b22[c_reg].str.contains("2b_Soft_ML_CascadeStar|2b_Soft_Star", na=False)
    & np.isclose(sub_b22[c_lam], 2.50)
].iloc[0]
hyb_row = sub_b22[
    sub_b22[c_reg].str.contains("3a_Hybrid", na=False)
    & np.isclose(sub_b22[c_lam], 2.50)
].iloc[0]

pareto_x = [uncon_row[c_dsse]] + list(soft_cliq[c_dsse]) + [hard_row[c_dsse]]
pareto_y_clique = [uncon_row[c_csat]] + list(soft_cliq[c_csat]) + [hard_row[c_csat]]
pareto_y_star = [uncon_row[c_ssat]] + list(soft_cliq[c_ssat]) + [hard_row[c_ssat]]
pareto_lams = ["0.0"] + [f"{v:.2f}" for v in soft_cliq[c_lam]] + [r"\infty"]

fig, ax = plt.subplots(figsize=(7.2, 4.7))

ax.plot(
    pareto_x, pareto_y_clique, '-o', color='#1f77b4', linewidth=2.0, markersize=6.5,
    label=r'Soft Clique PCCC ($\lambda \in [0, \infty)$) — Clique Sat.'
)
ax.plot(
    pareto_x, pareto_y_star, '--^', color='#17becf', linewidth=1.5, markersize=5.8, alpha=0.9,
    label=r'Soft Clique PCCC ($\lambda \in [0, \infty)$) — Star Sat.'
)
ax.scatter(
    [uncon_row[c_dsse]], [uncon_row[c_csat]], color='#d62728', marker='s', s=85, zorder=6,
    label=r'Unconstrained $K$-means ($\lambda = 0$)'
)
ax.scatter(
    [hard_row[c_dsse]], [hard_row[c_csat]], color='#111111', marker='D', s=80, zorder=6,
    label=r'Hard Clique PCCC ($\lambda \to \infty$)'
)
ax.scatter(
    [star_row[c_dsse]], [star_row[c_csat]], color='#2ca02c', marker='P', s=130, zorder=7,
    label=r'Soft Cascade-Star ($\lambda = 2.50$, Clique Sat.)'
)
ax.scatter(
    [hyb_row[c_dsse]], [hyb_row[c_csat]], color='#ff7f0e', marker='*', s=185, zorder=8,
    label=r'Hybrid Hard-Core + Soft-Clique ($\lambda = 2.50$)'
)

offsets = {
    "0.0": (0.16, -0.45),
    "0.25": (0.16, -0.45),
    "0.50": (0.16, -0.50),
    "1.00": (0.16, -0.55),
    "2.50": (-1.05, 0.42),
    "5.00": (-0.65, 0.55),
    "10.00": (-0.65, 0.58),
    "25.00": (0.12, 0.48),
    r"\infty": (0.14, -0.35),
}
for x_pt, y_pt, l_str in zip(pareto_x, pareto_y_clique, pareto_lams):
    dx, dy = offsets.get(l_str, (0.15, -0.40))
    ax.annotate(
        rf"$\lambda={l_str}$",
        xy=(x_pt, y_pt),
        xytext=(x_pt + dx, y_pt + dy),
        fontsize=8.1,
        color='#111111' if l_str == r"\infty" else '#1f77b4',
        fontweight='bold' if l_str in ("1.00", "2.50", r"\infty") else 'normal'
    )

hyb_rt_str = f" ({hyb_row[c_rt22]:.2f} s)" if c_rt22 and pd.notna(hyb_row[c_rt22]) else ""
ax.annotate(
    f"Hybrid{hyb_rt_str}\n{hyb_row[c_csat]:.2f}% Sat.",
    xy=(hyb_row[c_dsse], hyb_row[c_csat]),
    xytext=(hyb_row[c_dsse] + 0.35, hyb_row[c_csat] - 1.35),
    ha='left', va='top',
    arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=1.2, shrinkA=2, shrinkB=5),
    fontsize=8.2, color='#c85a00', fontweight='bold'
)
ax.annotate(
    f"Cascade-Star\n({star_row[c_csat]:.2f}% Clique / {star_row[c_ssat]:.2f}% Star)",
    xy=(star_row[c_dsse], star_row[c_csat]),
    xytext=(star_row[c_dsse] - 1.95, star_row[c_csat] - 2.15),
    arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.0),
    fontsize=8.1, color='#1e7e1e', fontweight='bold'
)

x_max_pad = max(max(pareto_x), float(hyb_row[c_dsse]), float(star_row[c_dsse])) + 1.15
y_min_pad = min(min(pareto_y_clique), min(pareto_y_star)) - 1.5
ax.set_xlabel(r'Geometric Distortion, $\Delta\mathrm{SSE}\%$ vs. Unconstrained $K$-means')
ax.set_ylabel(r'Same-Event Constraint Satisfaction ($\%$)')
ax.set_title(r'Pareto Trade-Off: Geometric Distortion vs. Same-Event Coherence ($N = 3{,}174$)', fontweight='bold')
ax.set_xlim(-0.4, max(7.35, x_max_pad))
ax.set_ylim(min(88.0, y_min_pad), 101.4)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower right', frameon=True, framealpha=0.94, fontsize=7.9)
plt.tight_layout()
save_fig(fig, 'fig_lambda_pareto_2022')


# ------------------------------------------------------------------------------
# SHARED DATA ALIGNMENT FOR FIGURES 10 - 15 (K=4 ARCHETYPES & RECORD PLOTS)
# ------------------------------------------------------------------------------
df_assign = clean_str_cols(pd.read_csv(os.path.join(POWER_DIR, "step3_row_assignments_2022.csv")))
df_raw = clean_str_cols(pd.read_csv(os.path.join(POWER_DIR, "final_event_id_mapped.csv")))

c_cl_soft25 = pick_col(df_assign, [
    "cluster_2a_Soft_Clique_lam2.5",
    "cluster_2a_Soft_Clique_lam2.50",
    "cluster_2a_Soft_ML_Clique_lam2.5",
])
c_cause = pick_col(df_assign, ["Main_Cause", "Main Cause"])

pi_candidates = ["PI (MW) | Iterrupted Power (MW)", "PI_MW"]
dur_candidates = ["DurationSec"]
ens_candidates = ["EnergyLoss(MWh)", "EnergyLoss_MWh"]
kv_candidates = [
    "Source main voltage of power outage (kV)",
    "Source main voltage of\npower outage (kV)",
    "Voltage_kV",
]

has_feats_in_assign = all(
    any(" ".join(c.split()).lower() == " ".join(cand.split()).lower() for c in df_assign.columns)
    for cand in [pi_candidates[0], dur_candidates[0], ens_candidates[0]]
)

if has_feats_in_assign:
    df_2022_aligned = df_assign.copy()
elif "original_excel_row" in df_assign.columns and "original_excel_row" in df_raw.columns:
    df_2022_aligned = df_assign.merge(
        df_raw.drop_duplicates(subset=["original_excel_row"]),
        on="original_excel_row",
        how="left",
        suffixes=("", "_raw"),
    )
else:
    c_year = pick_col(df_raw, ["Year"])
    c_row_idx = pick_col(df_assign, ["processed_row_idx"])
    df_raw_2022 = df_raw[pd.to_numeric(df_raw[c_year], errors="coerce") == 2022].reset_index(drop=True)
    df_2022_aligned = df_raw_2022.iloc[df_assign[c_row_idx].astype(int).values].reset_index(drop=True)
    if "Main Cause" in df_2022_aligned.columns:
        assert (
            df_2022_aligned["Main Cause"].astype(str).str.strip()
            == df_assign[c_cause].astype(str).str.strip()
        ).all(), "Row alignment mismatch between step3_row_assignments_2022.csv and 2022 subset!"

c_pi = pick_col(df_2022_aligned, pi_candidates)
c_dur = pick_col(df_2022_aligned, dur_candidates)
c_ens = pick_col(df_2022_aligned, ens_candidates)
c_kv = pick_col(df_2022_aligned, kv_candidates)

arch_df = pd.DataFrame({
    "cluster": df_assign[c_cl_soft25].astype(int),
    "cause": df_assign[c_cause].astype(str).str.strip(),
    "pi_mw": pd.to_numeric(df_2022_aligned[c_pi], errors='coerce').clip(lower=0),
    "dur_sec": pd.to_numeric(df_2022_aligned[c_dur], errors='coerce').clip(lower=0),
    "ens_mwh": pd.to_numeric(df_2022_aligned[c_ens], errors='coerce').clip(lower=0),
    "kv": pd.to_numeric(df_2022_aligned[c_kv], errors='coerce').clip(lower=0),
})

cluster_ids = [0, 1, 2, 3]
cluster_counts = [int((arch_df["cluster"] == k).sum()) for k in cluster_ids]
counts_subtitle = (
    rf"(C0: $n = {cluster_counts[0]:,}$, C1: $n = {cluster_counts[1]:,}$, "
    rf"C2: $n = {cluster_counts[2]:,}$, C3: $n = {cluster_counts[3]:,}$)"
)

archetype_names = [
    "C0: Zero-Impact /\nMomentary Disturbances",
    "C1: Extended-Duration\nHigh-Energy HV Outages",
    "C2: Sub-Transmission (60 kV)\nGrid-Instability Outages",
    "C3: High-Power Short-\nDuration HV Outages"
]
box_colors = ['#4e79a7', '#59a14f', '#f28e2b', '#e15759']


# ------------------------------------------------------------------------------
# FIGURE 10a (fig_cluster_physical_profiles_2022): 2x2 Physical Box Plots
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6))
axes_flat = axes.flatten()

metric_specs = [
    ("pi_mw", r"Interrupted Power, $\mathrm{PI}$ ($\mathrm{MW}$)", r"(a) Interrupted Power, $\mathrm{PI}$", True),
    ("dur_sec", r"Outage Duration ($\mathrm{s}$)", r"(b) Outage Duration", True),
    ("ens_mwh", r"Energy Not Supplied, $E_{\mathrm{loss}}$ ($\mathrm{MWh}$)", r"(c) Energy Not Supplied, $E_{\mathrm{loss}}$", True),
    ("kv", r"Source Voltage ($\mathrm{kV}$)", r"(d) Source Voltage Level", False),
]

for m_idx, (col_name, ylabel, panel_title, use_symlog) in enumerate(metric_specs):
    ax_m = axes_flat[m_idx]
    data_by_c = [arch_df.loc[arch_df["cluster"] == k, col_name].dropna().values for k in cluster_ids]
    bp = ax_m.boxplot(
        data_by_c, positions=cluster_ids, widths=0.48,
        patch_artist=True, showfliers=False,
        medianprops=dict(color='black', linewidth=1.6),
        boxprops=dict(linewidth=0.95),
        whiskerprops=dict(linewidth=0.95),
        capprops=dict(linewidth=0.95),
    )
    for patch, bcol in zip(bp['boxes'], box_colors):
        patch.set_facecolor(bcol)
        patch.set_alpha(0.84)

    medians = [np.median(arr) if len(arr) > 0 else 0.0 for arr in data_by_c]
    ax_m.scatter(cluster_ids, medians, color='white', edgecolors='black', s=36, linewidths=1.0, zorder=5)

    if use_symlog:
        linthresh = 1.0 if col_name != "ens_mwh" else 0.1
        ax_m.set_yscale('symlog', linthresh=linthresh)

        upper_whiskers = []
        for arr in data_by_c:
            if len(arr) > 0:
                q25, q75 = np.percentile(arr, [25, 75])
                iqr = q75 - q25
                uw = arr[arr <= q75 + 1.5 * iqr]
                upper_whiskers.append(float(uw.max()) if len(uw) > 0 else float(q75))
        max_uw = max(upper_whiskers) if upper_whiskers else linthresh * 10
        max_exp = max(int(math.ceil(math.log10(max(max_uw, linthresh)))), int(math.log10(linthresh)) + 1)
        min_exp = int(round(math.log10(linthresh)))

        pos_ticks = [0.0] + [10.0 ** e for e in range(min_exp, max_exp + 1)]
        ax_m.set_ylim(bottom=-0.16 * linthresh, top=(10.0 ** max_exp) * 1.45)
        ax_m.yaxis.set_major_locator(mticker.FixedLocator(pos_ticks))
    else:
        ax_m.margins(y=0.10)

    ax_m.set_xticks(cluster_ids)
    ax_m.set_xticklabels([f"C{k}" for k in cluster_ids], fontsize=10.0)
    ax_m.set_ylabel(ylabel, fontsize=10.0)
    ax_m.set_title(panel_title, fontweight='bold', fontsize=10.8)
    ax_m.grid(True, linestyle='--', alpha=0.38)

archetype_legend_handles = [
    mpatches.Patch(facecolor=box_colors[0], edgecolor='black', alpha=0.84,
                   label="C0: Zero-Impact / Momentary Disturbances"),
    mpatches.Patch(facecolor=box_colors[1], edgecolor='black', alpha=0.84,
                   label="C1: Extended-Duration High-Energy HV Outages"),
    mpatches.Patch(facecolor=box_colors[2], edgecolor='black', alpha=0.84,
                   label="C2: Sub-Transmission (60 kV) Grid-Instability Outages"),
    mpatches.Patch(facecolor=box_colors[3], edgecolor='black', alpha=0.84,
                   label="C3: High-Power Short-Duration HV Outages"),
]
fig.suptitle(
    rf"Physical Feature Distributions Across Canonical $K = 4$ Archetypes"
    "\n"
    f"{counts_subtitle}",
    fontweight='bold', fontsize=11.3, y=0.99
)
fig.legend(
    handles=archetype_legend_handles, loc='lower center', bbox_to_anchor=(0.5, -0.04),
    ncol=2, frameon=True, framealpha=0.95, fontsize=9.0
)
plt.tight_layout(rect=[0, 0.05, 1, 0.93])
save_fig(fig, 'fig_cluster_physical_profiles_2022')


# ------------------------------------------------------------------------------
# FIGURE 10b (fig_cluster_root_causes_2022): Dedicated Root-Cause Composition
# ------------------------------------------------------------------------------
fig, ax_cause = plt.subplots(figsize=(8.8, 5.0))

top_causes = [
    "Weather Related",
    "Grid instability",
    "Unspecified user origin",
    "Equipment failure",
    "Human error",
]
cause_palette = {
    "Weather Related": "#1f77b4",
    "Grid instability": "#ff7f0e",
    "Unspecified user origin": "#7f7f7f",
    "Equipment failure": "#2ca02c",
    "Human error": "#9467bd",
    "Other Causes": "#d62728",
}
arch_df["cause_grouped"] = arch_df["cause"].where(arch_df["cause"].isin(top_causes), "Other Causes")
ordered_causes = top_causes + ["Other Causes"]

ct_pct = pd.crosstab(arch_df["cluster"], arch_df["cause_grouped"], normalize="index") * 100.0
for c_name in ordered_causes:
    if c_name not in ct_pct.columns:
        ct_pct[c_name] = 0.0
ct_pct = ct_pct[ordered_causes].reindex(cluster_ids, fill_value=0.0)

bottoms = np.zeros(len(cluster_ids))
x_pos = np.arange(len(cluster_ids))

for c_name in ordered_causes:
    vals = ct_pct[c_name].values
    ax_cause.bar(
        x_pos, vals, bottom=bottoms, width=0.50,
        color=cause_palette[c_name], edgecolor='white', linewidth=0.8, label=c_name
    )
    for k_i, v in enumerate(vals):
        if v >= 6.5:
            ax_cause.text(
                x_pos[k_i], bottoms[k_i] + v / 2.0, f"{v:.1f}%",
                ha='center', va='center', color='white', fontsize=9.0, fontweight='bold'
            )
    bottoms += vals

ax_cause.set_xticks(x_pos)
ax_cause.set_xticklabels(archetype_names, fontsize=9.4)
ax_cause.set_ylabel(r"Root-Cause Share ($\%$)", fontsize=10.5)
ax_cause.set_ylim(0, 104)
ax_cause.set_title(
    r"Root-Cause Composition Across Canonical $K = 4$ Archetypes (Soft Clique $\lambda = 2.50$)"
    "\n"
    f"{counts_subtitle}",
    fontweight='bold', fontsize=11.0
)
ax_cause.grid(True, axis='y', linestyle='--', alpha=0.38)
ax_cause.legend(
    loc='upper center', bbox_to_anchor=(0.5, -0.19), ncol=3,
    frameon=True, framealpha=0.95, fontsize=9.0
)
plt.tight_layout()
save_fig(fig, 'fig_cluster_root_causes_2022')


# ------------------------------------------------------------------------------
# FIGURE 11 (fig_event_splitting_audit_2022): Multi-Row Event Split Audit
# ------------------------------------------------------------------------------
df_split = clean_str_cols(pd.read_csv(os.path.join(POWER_DIR, "step3_event_split_analysis_2022.csv")))
c_s_reg = pick_col(df_split, ["regime"])
c_s_sub = pick_col(df_split, ["event_subset"])
c_s_pct = pick_col(df_split, ["pct_split"])
c_s_nev = pick_col(df_split, ["n_events"])

subsets_order = [
    "All_MultiRow_Events",
    "Homogeneous_Cause_Events",
    "Mixed_Cause_Events",
    "Cascade_Events",
]
subset_labels = []
for s in subsets_order:
    sub_rows = df_split[df_split[c_s_sub] == s]
    n_ev = int(sub_rows[c_s_nev].iloc[0]) if len(sub_rows) > 0 else 0
    clean_name = {
        "All_MultiRow_Events": "All Multi-Row\nEvents",
        "Homogeneous_Cause_Events": "Homogeneous-Cause\nEvents",
        "Mixed_Cause_Events": "Mixed-Cause\nEvents",
        "Cascade_Events": "Cascade\nEvents",
    }[s]
    subset_labels.append(f"{clean_name}\n({n_ev} events)")

regimes_order = [
    (r"^0_Unconstrained", r"Unconstrained $K$-means", "#7f7f7f"),
    (r"^2a_Soft.*Clique.*lam1\.0", r"Soft Clique ($\lambda = 1.00$)", "#6baed6"),
    (r"^2a_Soft.*Clique.*lam2\.5", r"Soft Clique ($\lambda = 2.50$)", "#1f77b4"),
    (r"^2b_Soft.*(Star|CascadeStar).*lam2\.5", r"Soft Cascade-Star ($\lambda = 2.50$)", "#2ca02c"),
    (r"^3a_Hybrid.*lam2\.5", r"Hybrid Hard-Core ($\lambda = 2.50$)", "#ff7f0e"),
]

fig, ax = plt.subplots(figsize=(7.6, 4.7))
n_groups = len(subsets_order)
n_bars = len(regimes_order)
bar_w = 0.155
x_idx = np.arange(n_groups)

for r_i, (reg_pattern, reg_label, r_col) in enumerate(regimes_order):
    reg_mask = df_split[c_s_reg].str.contains(reg_pattern, regex=True, na=False)
    if not reg_mask.any():
        available = sorted(df_split[c_s_reg].unique().tolist())
        raise ValueError(f"No rows matched '{reg_pattern}' in '{c_s_reg}'. Available: {available}")

    vals = []
    for s_key in subsets_order:
        match = df_split[reg_mask & (df_split[c_s_sub] == s_key)]
        if len(match) == 0:
            raise ValueError(f"Missing subset '{s_key}' for regime pattern '{reg_pattern}'")
        vals.append(float(match[c_s_pct].iloc[0]))

    offsets_x = x_idx + (r_i - (n_bars - 1) / 2.0) * bar_w
    bars = ax.bar(
        offsets_x, vals, width=bar_w * 0.94, color=r_col,
        edgecolor='black', linewidth=0.45, label=reg_label
    )
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.55,
            f"{v:.1f}%",
            ha='center', va='bottom', fontsize=6.9, rotation=90
        )

ax.set_xticks(x_idx)
ax.set_xticklabels(subset_labels, fontsize=9.3)
ax.set_ylabel(r"Fragmented (Split) Multi-Row Events ($\%$)")
ax.set_title(r"Multi-Row Event Fragmentation Across Operational Subsets ($N_{\mathrm{multi}} = 642$)", fontweight='bold')
ax.set_ylim(0, max(df_split[c_s_pct].max() * 1.24, 38))
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

plt.tight_layout()
save_fig(fig, 'fig_event_splitting_audit_2022')


# ------------------------------------------------------------------------------
# FIGURE 12 (fig_cross_cause_feasibility_2022): Cross-Cause CL Feasibility
# ------------------------------------------------------------------------------
df_feas = clean_str_cols(pd.read_csv(os.path.join(POWER_DIR, "step3_cross_cause_cl_feasibility_2022.csv")))
c_f_pct = pick_col(df_feas, ["cl_inject_pct"])
c_f_ncl = pick_col(df_feas, ["n_cross_cause_cl"])
c_f_set = pick_col(df_feas, ["setting"])
c_f_sta = pick_col(df_feas, ["status"])
c_f_sse = pick_col(df_feas, ["sse"])
c_f_msat = pick_col(df_feas, ["clique_sat_pct"])
c_f_csat = pick_col(df_feas, ["cl_sat_pct"])
c_f_rt = pick_col(df_feas, ["runtime_s", "Runtime_s", "solve_time_s"], required=False)

num_feas_cols = [c_f_pct, c_f_ncl, c_f_sse, c_f_msat, c_f_csat] + ([c_f_rt] if c_f_rt else [])
for col in num_feas_cols:
    df_feas[col] = pd.to_numeric(df_feas[col], errors='coerce')

hard_f = df_feas[df_feas[c_f_set].str.contains("Hard", case=False, na=False)].sort_values(c_f_pct)
soft_f = df_feas[df_feas[c_f_set].str.contains("Soft", case=False, na=False)].sort_values(c_f_pct)

inject_levels = sorted(soft_f[c_f_pct].unique())
x_ticks = np.arange(len(inject_levels))
x_tick_labels = [
    f"{int(p)}%\n({int(soft_f.loc[soft_f[c_f_pct] == p, c_f_ncl].iloc[0])} CLs)"
    for p in inject_levels
]

hard_is_opt = [
    100.0 if str(hard_f.loc[hard_f[c_f_pct] == p, c_f_sta].iloc[0]).strip().upper() == "OPTIMAL" else 0.0
    for p in inject_levels
]
soft_is_opt = [
    100.0 if str(soft_f.loc[soft_f[c_f_pct] == p, c_f_sta].iloc[0]).strip().upper() == "OPTIMAL" else 0.0
    for p in inject_levels
]

soft_cl_sat = [
    np.nan if int(soft_f.loc[soft_f[c_f_pct] == p, c_f_ncl].iloc[0]) == 0
    else float(soft_f.loc[soft_f[c_f_pct] == p, c_f_csat].iloc[0])
    for p in inject_levels
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4))

ax1.axvspan(0.5, len(inject_levels) - 0.5, color='#d62728', alpha=0.07, label='Hard MILP Infeasible Zone')
ax1.plot(
    x_ticks, hard_is_opt, '--s', color='#d62728', linewidth=2.2, markersize=7.2, alpha=0.80, zorder=3,
    label='Hard PCCC Feasibility (%)'
)
ax1.plot(
    x_ticks, soft_is_opt, '-o', color='#1f77b4', linewidth=2.0, markersize=6.5, zorder=4,
    label=r'Soft PCCC ($\lambda=2.50$) Feasibility (%)'
)
ax1.plot(
    x_ticks, soft_f[c_f_msat].values, ':^', color='#2ca02c', linewidth=1.7, markersize=6.2, zorder=5,
    label='Soft Same-Event Clique Sat. (%)'
)
ax1.plot(
    x_ticks, soft_cl_sat, '-.D', color='#ff7f0e', linewidth=1.7, markersize=5.6, zorder=6,
    label='Soft Cross-Cause CL Sat. (%)'
)

if len(soft_cl_sat) > 0 and pd.notna(soft_cl_sat[-1]):
    ax1.annotate(
        f"{soft_cl_sat[-1]:.2f}%",
        xy=(x_ticks[-1], soft_cl_sat[-1]),
        xytext=(x_ticks[-1] - 0.15, soft_cl_sat[-1] + 6.5),
        ha='right', va='bottom', fontsize=8.1, color='#c85a00', fontweight='bold'
    )

ax1.annotate(
    "Immediate Collapse\nat 1% (3 CL pairs):\nINFEASIBLE",
    xy=(1, 0), xytext=(1.35, 25),
    arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2),
    fontsize=8.2, color='#b2182b', fontweight='bold'
)
ax1.set_xticks(x_ticks)
ax1.set_xticklabels(x_tick_labels, fontsize=8.4)
ax1.set_xlabel(r'Cross-Cause Cannot-Link Injection Rate, $\rho_{\mathrm{CL}}$')
ax1.set_ylabel(r'Solver Feasibility / Satisfaction ($\%$)')
ax1.set_title(r'(a) MILP Feasibility & Satisfaction Boundary', fontweight='bold')
ax1.set_ylim(-6, 108)
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='center', bbox_to_anchor=(0.56, 0.62), frameon=True, framealpha=0.95, fontsize=7.7)

hard_sse_plot = [
    float(hard_f.loc[hard_f[c_f_pct] == p, c_f_sse].iloc[0])
    if str(hard_f.loc[hard_f[c_f_pct] == p, c_f_sta].iloc[0]).strip().upper() == "OPTIMAL" else np.nan
    for p in inject_levels
]
uncon_sse_val = float(uncon_row[c_sse]) if c_sse and pd.notna(uncon_row[c_sse]) else 102.85

ax2.axvspan(0.5, len(inject_levels) - 0.5, color='#d62728', alpha=0.07)
ax2.plot(
    x_ticks, soft_f[c_f_sse].values, '-o', color='#1f77b4', linewidth=2.0, markersize=6.5, zorder=4,
    label=r'Soft PCCC ($\lambda = 2.50$) Full-Space $\mathrm{SSE}$'
)
ax2.scatter(
    [0], [hard_sse_plot[0]], color='#d62728', marker='s', s=80, zorder=6,
    label=rf'Hard PCCC ($\rho_{{\mathrm{{CL}}}}=0\%$, $\mathrm{{SSE}}={hard_sse_plot[0]:.2f}$)'
)
ax2.axhline(
    uncon_sse_val, color='#7f7f7f', linestyle=':', linewidth=1.4,
    label=rf'Unconstrained Baseline ($\mathrm{{SSE}} = {uncon_sse_val:.2f}$)'
)

for xi, yi in zip(x_ticks, soft_f[c_f_sse].values):
    ax2.text(xi, yi + 0.35, f"{yi:.2f}", ha='center', va='bottom', fontsize=8.0, color='#1f77b4')

all_sse_vals = [v for v in list(soft_f[c_f_sse].values) + [hard_sse_plot[0], uncon_sse_val] if pd.notna(v)]
sse_low = min(all_sse_vals) - 1.35
sse_high = max(all_sse_vals) + 4.8

ax2.text(
    3.0, sse_low + 0.32 * (sse_high - sse_low),
    "Hard MILP:\nNo Feasible Partition\n($\\rho_{\\mathrm{CL}} \\geq 1\\%$)",
    ha='center', va='center', fontsize=8.6, color='#b2182b', fontweight='bold',
    bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#d62728', alpha=0.92)
)
ax2.set_xticks(x_ticks)
ax2.set_xticklabels(x_tick_labels, fontsize=8.4)
ax2.set_xlabel(r'Cross-Cause Cannot-Link Injection Rate, $\rho_{\mathrm{CL}}$')
ax2.set_ylabel(r'Full-Space Within-Cluster $\mathrm{SSE}$')
ax2.set_title(r'(b) Objective Stability Under Conflicting Supervision', fontweight='bold')
ax2.set_ylim(sse_low, sse_high)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=7.9)

plt.tight_layout()
save_fig(fig, 'fig_cross_cause_feasibility_2022')


# ------------------------------------------------------------------------------
# FIGURES 13a, 13b, 13c: RECORD-LEVEL CLUSTER DOT PLOTS ACROSS SCALING REGIMES
# (Standalone single-panel plots; no text labels on data points)
# ------------------------------------------------------------------------------
X_lin_2022 = arch_df[["pi_mw", "dur_sec", "ens_mwh", "kv"]].to_numpy(dtype=float)
X_log_2022 = np.log1p(np.maximum(X_lin_2022, 0.0))

X_lin_mm = MinMaxScaler().fit_transform(X_lin_2022)
X_lin_zs = StandardScaler().fit_transform(X_lin_2022)
X_log_mm = MinMaxScaler().fit_transform(X_log_2022)

km_lin_mm = KMeans(n_clusters=4, n_init=20, random_state=42).fit(X_lin_mm)
lbl_lin_mm = km_lin_mm.labels_
sil_lin_mm = silhouette_score(X_lin_mm, lbl_lin_mm)

km_lin_zs = KMeans(n_clusters=4, n_init=20, random_state=42).fit(X_lin_zs)
lbl_lin_zs = km_lin_zs.labels_
sil_lin_zs = silhouette_score(X_lin_zs, lbl_lin_zs)

lbl_log_sc = arch_df["cluster"].to_numpy(dtype=int)
sil_log_sc = silhouette_score(X_log_mm, lbl_log_sc)

pi_vals = arch_df["pi_mw"].to_numpy(dtype=float)
dur_vals = arch_df["dur_sec"].to_numpy(dtype=float)
ens_vals = arch_df["ens_mwh"].to_numpy(dtype=float)

# Distinct dot colors: Cluster 0 = Green, Cluster 1 = Gold/Yellow, Cluster 2 = Blue, Cluster 3 = Red
dot_colors_k4 = ["#2ca02c", "#eab308", "#1f77b4", "#d62728"]


def plot_scaling_dot_regime(
    labels_vec: np.ndarray,
    title_str: str,
    stem: str,
    highlight_singletons: bool = True,
) -> None:
    """Single-panel PI vs. ENS record scatter colored by K=4 cluster assignment."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    counts = np.bincount(labels_vec, minlength=4)
    bulk_id = int(np.argmax(counts))
    draw_order = (
        [bulk_id] + [k for k in range(4) if k != bulk_id]
        if highlight_singletons else [0, 1, 2, 3]
    )

    for k in draw_order:
        mask = (labels_vec == k)
        n_k = int(counts[k])
        is_singleton = highlight_singletons and (k != bulk_id) and (0 < n_k <= 15)
        ax.scatter(
            pi_vals[mask],
            ens_vals[mask],
            s=85 if is_singleton else 22,
            marker="o",
            facecolor=dot_colors_k4[k],
            edgecolor="black" if is_singleton else "none",
            linewidth=0.95 if is_singleton else 0.0,
            alpha=0.92 if is_singleton else 0.65,
            zorder=6 if is_singleton else (3 + k),
        )

    legend_handles = []
    for k in range(4):
        n_k = int(counts[k])
        pct_k = n_k / len(labels_vec) * 100.0
        legend_handles.append(
            Line2D(
                [0], [0], marker="o", color="none",
                markerfacecolor=dot_colors_k4[k],
                markeredgecolor="black" if (highlight_singletons and k != bulk_id and 0 < n_k <= 15) else "none",
                markersize=8.5 if (highlight_singletons and k != bulk_id and 0 < n_k <= 15) else 6.8,
                label=f"Cluster {k}: $n = {n_k:,}$ ({pct_k:.2f}%)",
            )
        )

    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"Interrupted Active Power, $\mathrm{PI}$ ($\mathrm{MW}$)")
    ax.set_ylabel(r"Energy Not Supplied, $E_{\mathrm{loss}}$ ($\mathrm{MWh}$)")
    ax.set_title(title_str, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.38)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.95, fontsize=8.5)
    plt.tight_layout()
    save_fig(fig, stem)


plot_scaling_dot_regime(
    lbl_lin_mm,
    rf"Record-Level Cluster Assignments: Linear + MinMax $[0, 1]$ ($N = {len(arch_df):,}$, $\bar{{S}} = {sil_lin_mm:.4f}$)",
    "fig_scaling_dots_linear_minmax_2022",
    highlight_singletons=True,
)
plot_scaling_dot_regime(
    lbl_lin_zs,
    rf"Record-Level Cluster Assignments: Linear + Z-Score ($N = {len(arch_df):,}$, $\bar{{S}} = {sil_lin_zs:.4f}$)",
    "fig_scaling_dots_linear_zscore_2022",
    highlight_singletons=True,
)
plot_scaling_dot_regime(
    lbl_log_sc,
    rf"Record-Level Cluster Assignments: Log1p-All4 + MinMax ($\lambda = 2.50$, $\bar{{S}} = {sil_log_sc:.4f}$)",
    "fig_scaling_dots_log1p_minmax_2022",
    highlight_singletons=False,
)


# ------------------------------------------------------------------------------
# FIGURES 14 & 15: MULTI-ROW EVENT RECORD-LEVEL CLUSTER ASSIGNMENTS
# (Standalone single-panel plots; marker area encodes per-record E_loss MWh;
#  no text labels on data points)
# ------------------------------------------------------------------------------
c_cl_uncon = pick_col(df_assign, [
    "cluster_0_Unconstrained_KMeans",
    "cluster_0_Unconstrained",
    "0_Unconstrained_KMeans",
    "0_Unconstrained",
])
c_cl_star25 = pick_col(df_assign, [
    "cluster_2b_Soft_CascadeStar_lam2.5",
    "cluster_2b_Soft_Star_lam2.5",
    "cluster_2b_Soft_ML_CascadeStar_lam2.5",
], required=False)
c_cl_hyb25 = pick_col(df_assign, [
    "cluster_3a_Hybrid_lam2.5",
    "cluster_3a_Hybrid_lam2.50",
    "cluster_3a_Hybrid_HardCore_lam2.5",
], required=False)
c_cl_hard = pick_col(df_assign, [
    "cluster_1a_Hard_ML_Clique",
    "cluster_1a_Hard_Clique",
], required=False)

ev_source_df = df_2022_aligned if any(
    "unique event" in str(c).lower() or "event_id" in str(c).lower() or "event id" in str(c).lower()
    for c in df_2022_aligned.columns
) else df_assign
c_ev_id = pick_col(ev_source_df, ["Unique Event Identifier", "Unique_Event_Identifier", "Event_ID", "event_id"])


def plot_single_event_dots(
    event_id_str: str,
    col_cluster: str,
    regime_label: str,
    stem: str,
) -> tuple[int, float, dict[int, int]]:
    """Single-panel Duration vs. PI scatter for a specific multi-row event."""
    mask = (ev_source_df[c_ev_id].astype(str).str.strip() == event_id_str)
    idx_np = mask.to_numpy()
    d_sub = dur_vals[idx_np]
    p_sub = pi_vals[idx_np]
    e_sub = ens_vals[idx_np]
    c_sub = df_assign.loc[mask, col_cluster].astype(int).to_numpy()

    m_e = len(d_sub)
    tot_e = float(e_sub.sum())
    max_e = max(float(e_sub.max()), 1e-6)

    def area_fn(val):
        return 52.0 + 215.0 * (np.asarray(val) / max_e)

    sizes = area_fn(e_sub)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    cluster_handles = []
    counts_dict: dict[int, int] = {}

    for k in range(4):
        mk = (c_sub == k)
        nk = int(mk.sum())
        if nk == 0:
            continue
        counts_dict[k] = nk
        ek = float(e_sub[mk].sum())
        ax.scatter(
            d_sub[mk],
            p_sub[mk],
            s=sizes[mk],
            marker="o",
            facecolor=dot_colors_k4[k],
            edgecolor="black",
            linewidth=0.95,
            alpha=0.86,
            zorder=5,
        )
        cluster_handles.append(
            Line2D(
                [0], [0], marker="o", color="none",
                markerfacecolor=dot_colors_k4[k], markeredgecolor="black",
                markersize=8.2,
                label=rf"Cluster {k}: $n = {nk}/{m_e}$ ($\sum E_{{\mathrm{{loss}}}} = {ek:.2f}\,\mathrm{{MWh}}$)",
            )
        )

    ref_vals = sorted({max(0.1, round(max_e * 0.05, 1)), max(1.0, round(max_e * 0.35, 1)), max(2.0, round(max_e * 0.90, 1))})
    size_handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor="#d9d9d9", markeredgecolor="#333333",
            markersize=float(np.sqrt(area_fn(v))),
            label=rf"$E_{{\mathrm{{loss}}}} \approx {v:g}\,\mathrm{{MWh}}$",
        )
        for v in ref_vals
    ]

    ax.set_xscale("symlog", linthresh=10.0)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel(r"Component Outage Duration, $D$ ($\mathrm{s}$)")
    ax.set_ylabel(r"Interrupted Active Power, $\mathrm{PI}$ ($\mathrm{MW}$)")
    ax.set_title(
        rf"Event {event_id_str} ($m_e = {m_e}$, $\sum E_{{\mathrm{{loss}}}} = {tot_e:.2f}\,\mathrm{{MWh}}$): {regime_label}",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.grid(True, linestyle="--", alpha=0.38)

    leg1 = ax.legend(handles=cluster_handles, loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)
    ax.add_artist(leg1)
    ax.legend(
        handles=size_handles, loc="lower right", title=r"Marker Area $\propto E_{\mathrm{loss}}$",
        title_fontsize=8.0, frameon=True, framealpha=0.95, fontsize=8.0, labelspacing=0.6
    )

    plt.tight_layout()
    save_fig(fig, stem)
    return m_e, tot_e, counts_dict


# 14a & 14b: Exact empirical plots for storm cascade 2022-02#385
target_ev_385 = "2022-02#385"
if int((ev_source_df[c_ev_id].astype(str).str.strip() == target_ev_385).sum()) > 0:
    plot_single_event_dots(
        target_ev_385,
        c_cl_uncon,
        r"Unconstrained $K$-means ($\lambda = 0$)",
        "fig_cascade_385_unconstrained_2022",
    )
    plot_single_event_dots(
        target_ev_385,
        c_cl_soft25,
        r"Soft Clique PCCC ($\lambda = 2.50$)",
        "fig_cascade_385_soft_clique_2022",
    )

# 15a & 15b: Largest multi-row event split by Unconstrained & unified by Soft+Hybrid
ev_series = ev_source_df[c_ev_id].astype(str).str.strip()
ev_audit_rows = []
for eid, grp in df_assign.groupby(ev_series):
    m_cnt = len(grp)
    if m_cnt < 2:
        continue
    u_clusters = grp[c_cl_uncon].astype(int).nunique()
    s_clusters = grp[c_cl_soft25].astype(int).nunique()
    h_clusters = grp[c_cl_hyb25].astype(int).nunique() if c_cl_hyb25 else s_clusters
    if u_clusters >= 2 and s_clusters == 1 and h_clusters == 1:
        tot_ens_g = float(ens_vals[grp.index.to_numpy()].sum())
        unified_cid = int(grp[c_cl_soft25].astype(int).iloc[0])
        ev_audit_rows.append((m_cnt, tot_ens_g, eid, u_clusters, unified_cid))

ev_audit_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
if len(ev_audit_rows) > 0:
    best_m, best_ens, best_eid, best_u_k, best_cid = ev_audit_rows[0]
    plot_single_event_dots(
        best_eid,
        c_cl_uncon,
        r"Unconstrained $K$-means ($\lambda = 0$)",
        "fig_unified_cascade_unconstrained_2022",
    )
    plot_single_event_dots(
        best_eid,
        c_cl_soft25,
        r"Soft Clique & Hybrid ($\lambda = 2.50$)",
        "fig_unified_cascade_soft_clique_2022",
    )


# ==============================================================================
# CONSOLE AUDIT SUMMARY FOR LATEX TABLES & TEXT VERIFICATION
# ==============================================================================
print("\n" + "=" * 78)
print("SUMMARY METRICS FOR LATEX TABLES & TEXT (VERIFY AGAINST CHAPTER 4)")
print("=" * 78)

print("\n--- [Table 4.2] Matched-Feasible ARI (Appendicitis Noise Matrix) ---")
for l_val in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    m_sub = matched_df[np.isclose(matched_df['Noise_Lower_Bound_l'], l_val)]
    print(
        f"l = {l_val:.2f} (n_matched = {len(m_sub):2d}/12): "
        f"Hard ARI = {m_sub['ARI_hard'].mean():.4f} +/- {m_sub['ARI_hard'].std():.4f} | "
        f"Soft Matched ARI = {m_sub['ARI_soft'].mean():.4f} +/- {m_sub['ARI_soft'].std():.4f}"
    )
print(
    f"Overall Matched (n = {len(matched_df)}/72): "
    f"Hard ARI = {matched_df['ARI_hard'].mean():.4f} +/- {matched_df['ARI_hard'].std():.4f} | "
    f"Soft Matched ARI = {matched_df['ARI_soft'].mean():.4f} +/- {matched_df['ARI_soft'].std():.4f}"
)
print(
    f"Overall All-Runs Soft (n = {len(soft_df)}/72): "
    f"Soft All-Runs ARI = {soft_df['ARI'].mean():.4f} +/- {soft_df['ARI'].std():.4f}"
)

print("\n--- [Section 4.3.1] 2022 TERNA K=4 Cluster Sizes Across Scaling Regimes ---")
print(f"  Linear + MinMax [0, 1] (C0..C3): {np.bincount(lbl_lin_mm, minlength=4).tolist()}")
print(f"  Linear + Z-Score      (C0..C3): {np.bincount(lbl_lin_zs, minlength=4).tolist()}")
print(f"  Log1p-All4 + MinMax   (C0..C3): {np.bincount(lbl_log_sc, minlength=4).tolist()}")

print("\n--- [Section 4.4.2] Storm Cascade 2022-02#385 Across ALL Solver Regimes ---")
mask_385 = (ev_series == target_ev_385)
if int(mask_385.sum()) > 0:
    for label_reg, col_reg in [
        ("Unconstrained (lam=0)", c_cl_uncon),
        ("Soft Clique (lam=2.50)", c_cl_soft25),
        ("Soft Cascade-Star (lam=2.50)", c_cl_star25),
        ("Hybrid (lam=2.50)", c_cl_hyb25),
        ("Hard Clique (lam=inf)", c_cl_hard),
    ]:
        if col_reg and col_reg in df_assign.columns:
            vc = df_assign.loc[mask_385, col_reg].astype(int).value_counts().to_dict()
            print(f"  {label_reg:<30s}: {vc}")

print("\n--- [Section 4.4.2] Top Events Split by Unconstrained & Unified by Soft+Hybrid ---")
for rank_i, (m_c, e_sum, eid_str, u_k, u_cid) in enumerate(ev_audit_rows[:10], start=1):
    print(f"  #{rank_i:2d}: {eid_str:<16s} | m_e = {m_c:2d} | E_loss = {e_sum:7.2f} MWh | Unified -> Cluster {u_cid}")

print("\n--- [Table 4.5] 2022 TERNA Event-Splitting Audit (All_MultiRow_Events) ---")
all_multi = df_split[df_split[c_s_sub] == "All_MultiRow_Events"]
for _, r in all_multi.iterrows():
    n_ev = int(r[c_s_nev])
    pct_sp = float(r[c_s_pct])
    n_sp = int(round(n_ev * pct_sp / 100.0))
    n_intact = n_ev - n_sp
    print(f"  {r[c_s_reg]:<35s}: {n_intact}/{n_ev} intact ({100.0 - pct_sp:.2f}%), split = {pct_sp:.2f}%")

print("\n--- [Tables 4.6 & 4.7] Cross-Cause Cannot-Link Injection (2022) ---")
for p in inject_levels:
    hr = hard_f[hard_f[c_f_pct] == p].iloc[0]
    sr = soft_f[soft_f[c_f_pct] == p].iloc[0]
    n_cl = int(sr[c_f_ncl])
    dsse_pct = ((float(sr[c_f_sse]) - uncon_sse_val) / uncon_sse_val) * 100.0
    n_cl_sat = int(round(n_cl * float(sr[c_f_csat]) / 100.0)) if n_cl > 0 else 0
    rt_str = f"{float(sr[c_f_rt]):.2f}s" if c_f_rt and pd.notna(sr[c_f_rt]) else "N/A"
    print(
        f"  Inject {int(p):3d}% ({n_cl:3d} CLs) | Hard: {hr[c_f_sta]:<10s} (SSE={hr[c_f_sse]}) | "
        f"Soft: {sr[c_f_sta]:<7s}, SSE={float(sr[c_f_sse]):.2f} (+{dsse_pct:.2f}%), "
        f"CliqueSat={float(sr[c_f_msat]):.2f}%, CLSat={float(sr[c_f_csat]):.2f}% ({n_cl_sat}/{n_cl}), Time={rt_str}"
    )

print(f"\nAll publication figures (PNG + PDF) saved exclusively to '{FIG_DIR}'.")
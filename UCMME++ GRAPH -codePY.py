import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox


# ==============================================================================
# 1. MATHEMATICAL FUNCTION & ASYMPTOTE DEFINITION
# ==============================================================================
def f_cognitive_gating(
    omega_u: np.ndarray,
    gamma: float = 1.0,
    kappa: float = 0.5,
    p: float = 2.0,
    r: float = 0.5,
) -> np.ndarray:
    r"""
    Unified Cognitive State Bounded Rational Compression Response:
        f(\Omega_U) = \frac{\Omega_U \tanh(\gamma \Omega_U)}{(1 + \kappa |\Omega_U|^p)^r}

    With parameters \gamma = 1, \kappa = 0.5, p = 2, r = 0.5:
        f(\Omega_U) = \Omega_U \tanh(\Omega_U) / \sqrt{1 + 0.5 \Omega_U^2}
    """
    numerator = omega_u * np.tanh(gamma * omega_u)
    denominator = (1.0 + kappa * (np.abs(omega_u) ** p)) ** r
    return numerator / denominator


def compute_horizontal_asymptote(
    gamma: float = 1.0,
    kappa: float = 0.5,
    p: float = 2.0,
    r: float = 0.5,
) -> float:
    r"""
    For p * r = 1 and nonzero gamma, the horizontal limit is
    sign(gamma) * kappa**(-r). For p * r > 1, it is zero; for p * r < 1,
    no finite horizontal asymptote exists.
    """
    if kappa <= 0.0 or p <= 0.0 or r <= 0.0:
        raise ValueError("kappa, p, and r must be positive.")
    power_product = p * r
    if gamma == 0.0:
        return 0.0
    if np.isclose(power_product, 1.0, rtol=1e-12, atol=1e-12):
        return float(np.sign(gamma) * kappa ** (-r))
    if power_product > 1.0:
        return 0.0
    raise ValueError("No finite horizontal asymptote exists when p * r < 1.")


# ==============================================================================
# 2. COMPLETE PLOT + KEY DATA & COGNITIVE GATING STATES TABLE
# ==============================================================================
def plot_ucmme_gating_curve_and_table(
    save_path: str = "ucmme_cognitive_gating_plot.png",
    show: bool = True,
):
    # Parameters specified in the diagram
    gamma, kappa, p, r = 1.0, 0.5, 2.0, 0.5
    asymptote_y = compute_horizontal_asymptote(
        gamma=gamma, kappa=kappa, p=p, r=r
    )

    # Continuous curve domain
    omega_grid = np.linspace(-6.0, 6.0, 2001)
    f_grid = f_cognitive_gating(omega_grid, gamma=gamma, kappa=kappa, p=p, r=r)

    # Exact 9 key points and cognitive state descriptions from Table 1
    key_points = [
        (-6.00, "Saturated asymptotic plateau (negative extreme)", (-5.95, 1.24), "left"),
        (-4.00, "High activation buffer zone", (-4.48, 1.18), "left"),
        (-2.00, "Moderate cognitive gating response", (-3.05, 0.90), "left"),
        (-1.00, "Transition inflection region", (-2.12, 0.34), "left"),
        (0.00,  "Global Minimum / Origin (Zero activation)", (0.14, -0.05), "left"),
        (1.00,  "Transition inflection region", (0.72, 0.34), "left"),
        (2.00,  "Moderate cognitive gating response", (1.68, 0.90), "left"),
        (4.00,  "High activation buffer zone", (3.32, 1.18), "left"),
        (6.00,  "Saturated asymptotic plateau (positive extreme)", (4.72, 1.24), "left"),
    ]

    key_x = np.array([pt[0] for pt in key_points])
    key_y = f_cognitive_gating(key_x, gamma=gamma, kappa=kappa, p=p, r=r)

    # ==========================================================================
    # 3. FIGURE & LAYOUT CONFIGURATION (PURE WHITE BACKGROUND)
    # ==========================================================================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#4D5656",
        "axes.linewidth": 1.0,
    })

    fig = plt.figure(figsize=(13.5, 9.6), dpi=300, facecolor="white")
    gs = GridSpec(
        nrows=2,
        ncols=1,
        height_ratios=[1.55, 1.0],
        hspace=0.28,
        left=0.075,
        right=0.975,
        top=0.90,
        bottom=0.03,
    )

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("white")

    # ==========================================================================
    # 4. PLOT CURVE, HORIZONTAL ASYMPTOTE, MARKERS & CALLOUTS
    # ==========================================================================
    curve_color = "#546373"
    asymp_color = "#BDC3C7"

    # Horizontal asymptote from the configured gating parameters.
    ax.axhline(
        asymptote_y,
        color=asymp_color,
        linestyle=(0, (6, 5)),
        linewidth=1.6,
        zorder=2,
    )

    # Main response curve f(\Omega_U)
    ax.plot(
        omega_grid,
        f_grid,
        color=curve_color,
        linewidth=2.3,
        zorder=3,
    )

    # Highlighted scatter markers at all 9 key data points
    ax.scatter(
        key_x,
        key_y,
        s=52,
        facecolors="#AED6F1",
        edgecolors="#34495E",
        linewidths=1.4,
        zorder=5,
    )

    # Coordinate text labels at each of the 9 key data points
    for (x_val, _, (tx, ty), align), y_val in zip(key_points, key_y):
        ax.text(
            tx,
            ty,
            f"({x_val:.2f}, {y_val:.3f})",
            ha=align,
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#3B444B",
            zorder=6,
        )

    # Left and Right Horizontal Asymptote labels
    ax.text(
        -5.95,
        1.425,
        f"Horizontal Asymptote: y ≈ {asymptote_y:.3f}",
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#3B444B",
    )
    ax.text(
        5.95,
        1.425,
        f"Horizontal Asymptote: y ≈ {asymptote_y:.3f}",
        ha="right",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#3B444B",
    )

    # Equation Header & Parameter Legend Badge
    ax.text(
        0.50,
        1.145,
        "$f(\\Omega_U) = \\Omega_U \\tanh(\\Omega_U) / \\sqrt{(1 + 0.5\\,\\Omega_U^2)}$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#2C3E50",
    )

    legend_patch = Patch(
        facecolor=curve_color,
        edgecolor=curve_color,
        label="γ=1, κ=0.5, p=2, r=0.5",
    )
    leg = ax.legend(
        handles=[legend_patch],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.10),
        frameon=False,
        fontsize=10.0,
        handlelength=1.4,
        handleheight=1.1,
    )
    for text in leg.get_texts():
        text.set_color("#3B444B")
        text.set_fontweight("bold")

    # Axes formatting, gridlines, and spine styling
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-0.04, 1.52)
    ax.set_xticks(np.arange(-6, 7, 2))
    ax.set_yticks(np.arange(0.0, 1.5, 0.2))
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2", "1.4"])

    ax.set_xlabel("$\\Omega_U$", fontsize=10.5, fontweight="bold", labelpad=6, color="#2C3E50")
    ax.set_ylabel("$f(\\Omega_U)$", fontsize=10.5, fontweight="bold", labelpad=8, color="#2C3E50")
    ax.tick_params(axis="both", labelsize=9.5, colors="#2C3E50", length=0)

    # Subtle horizontal gridlines matching the clean publication layout
    ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#E5E8E8", zorder=0)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#7F8C8D")
    ax.spines["bottom"].set_color("#2C3E50")
    ax.spines["bottom"].set_linewidth(1.1)

    # ==========================================================================
    # 5. TABLE 1: KEY DATA AND COGNITIVE GATING STATES (BOTTOM PANEL)
    # ==========================================================================
    ax_table = fig.add_subplot(gs[1])
    ax_table.axis("off")

    ax_table.text(
        0.50,
        1.04,
        "Table 1: Key Data and Cognitive Gating States",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#1C2833",
        transform=ax_table.transAxes,
    )

    col_labels = [
        "Input ($\\Omega_U$)",
        "Output $f(\\Omega_U)$",
        "Cognitive State Description",
    ]

    table_rows = []
    for (x_val, desc, _, _), y_val in zip(key_points, key_y):
        table_rows.append([
            f"{x_val:.2f}",
            f"{y_val:.3f}",
            desc,
        ])

    table = ax_table.table(
        cellText=table_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colWidths=[0.18, 0.20, 0.62],
        bbox=Bbox.from_bounds(0.04, 0.0, 0.92, 0.98),
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)

    # Clean horizontal rule styling matching Table 1
    for (row_idx, _), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.visible_edges = "horizontal"
        cell.set_edgecolor("#AEB6BF")
        cell.set_linewidth(0.8)
        if row_idx == 0:
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#1C2833")
            cell.set_edgecolor("#2C3E50")
            cell.set_linewidth(1.1)
        elif row_idx == len(table_rows):
            cell.get_text().set_color("#2C3E50")
            cell.set_edgecolor("#2C3E50")
            cell.set_linewidth(1.1)
        else:
            cell.get_text().set_color("#2C3E50")

    for text in fig.findobj(match=Text):
        if text.get_text().strip():
            text.set_fontsize(text.get_fontsize() * 1.18)
    fig.savefig(save_path, dpi=360, facecolor="white")
    print(f"Saved UCMME++ Cognitive Gating Curve & Table 1 to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_ucmme_gating_curve_and_table(save_path="ucmme_cognitive_gating_plot.png", show=True)
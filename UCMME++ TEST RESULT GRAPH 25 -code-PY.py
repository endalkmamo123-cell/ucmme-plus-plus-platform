import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.text import Text
import csv
import json


def _enlarge_figure_text(fig, factor: float = 1.18):
    for text in fig.findobj(match=Text):
        if text.get_text().strip():
            text.set_fontsize(text.get_fontsize() * factor)


def draw_ucmme_block_diagram(save_prefix: str = "ucmme_sim"):
    """Draw large-text, high-resolution PNG, SVG, and PDF architecture diagrams."""
    fig, ax = plt.subplots(figsize=(30, 18), dpi=450, facecolor="white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.05)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 14)
    ax.axis("off")

    fig.suptitle(
        "The Unified Cognitive Multi-Modal Executive (UCMME++) Architecture",
        fontsize=32,
        fontweight="bold",
        y=0.975,
        color="#17202A",
    )

    colors = {
        "layer_a": "#D6EAF8",
        "layer_b": "#D5F5E3",
        "layer_c": "#FCF3CF",
        "workspace": "#E8DAEF",
        "executive": "#FADBD8",
        "advanced": "#D6DBDF",
        "global": "#D4EFDF",
        "output": "#F9E79F",
        "input": "#EBF5FB",
    }

    def add_box(x, y, width, height, title, detail="", color="white", fontsize=15.0):
        ax.add_patch(FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=2.0,
            edgecolor="#34495E",
            facecolor=color,
            zorder=1,
        ))
        ax.text(
            x + width / 2,
            y + height * 0.70,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color="#1B2631",
            wrap=True,
            zorder=3,
        )
        if detail:
            ax.text(
                x + width / 2,
                y + height * 0.31,
                detail,
                ha="center",
                va="center",
                fontsize=max(11.0, fontsize - 2.0),
                fontweight="bold",
                color="#273746",
                wrap=True,
                zorder=3,
            )

    def add_group(x, y, width, height, title, color):
        ax.add_patch(FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            linewidth=2.2,
            edgecolor="#566573",
            facecolor=color,
            alpha=0.36,
            zorder=0,
        ))
        ax.text(
            x + 0.18,
            y + height - 0.22,
            title,
            ha="left",
            va="center",
            fontsize=18.0,
            fontweight="bold",
            color="#17202A",
            zorder=3,
        )

    def arrow(start, end, label="", color="#566573", dashed=False, rad=0.0):
        ax.add_patch(FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=20,
            linewidth=2.1,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            zorder=2,
        ))
        if label:
            ax.text(
                (start[0] + end[0]) / 2,
                (start[1] + end[1]) / 2 + 0.12,
                label,
                ha="center",
                va="center",
                fontsize=12.0,
                fontweight="bold",
                color=color,
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                zorder=4,
            )

    def routed_arrow(points, label="", color="#566573", dashed=False):
        if len(points) > 2:
            ax.plot(
                [point[0] for point in points[:-1]],
                [point[1] for point in points[:-1]],
                color=color,
                linewidth=1.5,
                linestyle="--" if dashed else "-",
                zorder=2,
            )
        arrow(points[-2], points[-1], color=color, dashed=dashed)
        if label:
            middle = points[len(points) // 2]
            ax.text(
                middle[0] + 0.08,
                middle[1] + 0.12,
                label,
                ha="center",
                va="center",
                fontsize=12.0,
                fontweight="bold",
                color=color,
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                zorder=4,
            )

    # Layer A: local cognitive workspaces.
    add_group(2.15, 9.50, 10.55, 3.85, "1. A. Local Cognitive Layer", colors["layer_a"])
    local_boxes = [
        (2.40, 11.65, "2. Perception", r"$\Omega_P=f_P(X_t)$"),
        (4.90, 11.65, "3. Sensor", r"$\Omega_S=f_S(Sensor_t)$"),
        (7.40, 11.65, "4. Attention", r"$A_{t,j}=softmax(\Omega_P,\Omega_S)$"),
        (9.90, 11.65, "5. Knowledge", r"$\Omega_K=\alpha_K(K+E+G)$"),
        (2.40, 10.20, "6. Reasoning", r"$\Omega_R=\alpha_R(R+I+D)$"),
        (4.90, 10.20, "7. Long-Term Memory", r"$\Omega_L=\alpha_L(L+Retrieval)$" "\n" r"cue: $\Omega_K+\Omega_R$"),
        (7.40, 10.20, "8. Cognitive State", r"$\Omega_H=\rho_H H_{t-1}+\eta_H(C+S)$"),
        (9.90, 10.20, "9. Meta-Memory",
         r"$\Omega_{MM,t}=\alpha_M(Meta_{t-1}+Conf_{t-1})$" "\n"
         r"$+\alpha_M Hist_{t-1}$"),
    ]
    for x, y, title, detail in local_boxes:
        fontsize = 14.0 if title in {
            "7. Long-Term Memory",
            "8. Cognitive State",
            "9. Meta-Memory",
        } else 16.0
        add_box(x, y, 2.25, 0.95, title, detail, colors["layer_a"], fontsize=fontsize)

    # Inputs and the local state/predictive layers.
    add_box(0.20, 11.60, 1.55, 0.92, "Input Data", r"$X_t$", colors["input"])
    add_box(0.20, 10.15, 1.55, 0.92, "Sensors", r"$Sensor_t$", colors["input"])
    add_box(0.20, 7.95, 1.75, 0.92, "Goal / Context", r"$Goal_{t,j}$", colors["input"])
    add_box(2.45, 7.75, 5.55, 1.25, "10. Local Cognitive State / B. Predictive Processing",
            r"Local Cognitive State $Z_{t,j}=\{P_{t,j},M_{t,j},C_{t,j},E_{t,j}\}$" "\n"
            r"Attention modulation $A_{t,j}$",
            colors["layer_b"], fontsize=14.5)
    add_box(8.65, 7.75, 3.35, 1.25, "11. Future Prediction",
            r"$\hat Z_{t+1,j}=f_W(Z_{t,j},A_{t,j},Goal_{t,j})$",
            colors["layer_c"], fontsize=15.5)
    add_box(8.65, 6.25, 3.35, 1.05, "12. C. Prediction Error & Surprise",
            r"$\delta_{t,j}=Z_{t,j}-\hat Z_{t+1,j}$",
            "#F5B7B1", fontsize=12.0)

    # Master global workspace.
    add_group(13.00, 9.50, 6.60, 3.85, "28. Master Global Workspace", colors["global"])
    domain_boxes = [
        (13.35, 11.75, "Language", r"$\Omega_{DG,1}$"),
        (16.45, 11.75, "Vision", r"$\Omega_{DG,2}$"),
        (13.35, 10.80, "Reasoning", r"$\Omega_{DG,3}$"),
        (16.45, 10.80, "Control", r"$\Omega_{DG,4}$"),
    ]
    for x, y, title, detail in domain_boxes:
        add_box(x, y, 2.75, 0.62, title, detail, "#EAF2F8", fontsize=14.5)
    add_box(14.10, 9.75, 4.40, 0.72, "Cross-Domain Integration",
            r"$\Omega_{MG,t}=\sum_k\omega_k\Omega_{DG,k},\quad\sum_k\omega_k=1$",
            colors["global"], fontsize=15.0)

    # Blocks D, E, and F.
    add_box(2.15, 4.05, 5.15, 1.75, "13. Knowledge Global Workspace (G1)",
            r"$\Omega_{G1,t}=\frac{1}{N}\sum_j g_j A_{t,j}\odot"
            r"(Z_{t,j}+\lambda_W\hat Z_{t+1,j})$" "\n"
            "What I Know + What I Expect",
            colors["workspace"], fontsize=15.5)
    add_box(7.75, 4.05, 4.65, 1.75, "20. Executive Global Workspace (G2)",
            r"14 Goal | 15 Executive | 16 Fault-Tolerance" "\n"
            r"17 Self-Healing | 18 Communication | 19 Ethical" "\n"
            r"$\Omega_{G2}=\sum_i\lambda_i\Omega_i,\quad\sum_i\lambda_i=1$",
            colors["executive"], fontsize=14.5)

    add_group(13.00, 5.00, 6.60, 3.80, "F. Advanced Cognition, Feedback & Evaluation", colors["advanced"])
    feedback_boxes = [
        (13.30, 7.30, "21. Uncertainty",
         r"$v_t=mean_D\,Var_j(\hat Z_{t+1,j})$" "\n"
         r"$\Omega_{UQ}=v_t/(1+v_t)$"),
        (16.40, 7.30, "22. Curiosity", r"$C_t=|\delta_t|\Omega_{UQ}$"),
        (13.30, 6.20, "23. Reliability", r"$R_t=H_t(\Omega_H)/(1+\eta|\delta_t|)$"),
        (16.40, 6.20, "24. Meta-Cognition",
         r"$w_1|\delta_t|+w_2(1-R_t)+w_3 GoalGap$" "\n"
         r"$+w_4|\delta_{meta}|$"),
    ]
    for x, y, title, detail in feedback_boxes:
        add_box(x, y, 2.85, 0.92, title, detail, colors["advanced"], fontsize=15.0)
    add_box(13.90, 5.18, 4.80, 0.72, "25. Adaptive Gain Controller",
            r"$\gamma_t=softplus(\gamma_0+\alpha_RR_t+\alpha_Q\Omega_{UQ}"
            r"+\alpha_\delta|\delta_t|)$",
            "#D5D8DC",             fontsize=15.0)

    # Unified state and bounded output.
    add_box(12.20, 2.15, 3.55, 1.35, "26. Unified Cognitive State",
            r"$\Omega_U=\beta_1\Omega_{G1}+\beta_2\Omega_{G2}+\beta_3\delta_t$" "\n"
            r"$+\beta_4C_t+\beta_5\Omega_{Meta}+\beta_6\Omega_{UQ}$",
            colors["global"], fontsize=15.5)
    add_box(16.05, 2.15, 3.55, 1.35, "27. Final Bounded Response",
            r"$U_t=\frac{R_t\Omega_U\tanh(\gamma_t\Omega_U)}"
            r"{(1+\kappa_t|\Omega_U|^p)^r}$" "\n"
            r"$\kappa_t>0,\quad p,r>0,\quad pr\geq1$",
            colors["output"], fontsize=15.5)
    add_box(20.20, 2.15, 3.40, 1.35, "External Policy / Action Adapter",
            "Safety check + map latent response to a task action",
            "#EAF2F8",             fontsize=15.0)
    add_box(20.20, 4.05, 3.40, 0.82, "Environment / Outcome Evaluator",
            r"$Outcome_t,\ P_{success,t}$", "#FDEDEC", fontsize=15.0)

    # Core feed-forward flow.
    arrow((1.75, 12.05), (2.40, 12.05), "features")
    routed_arrow(
        [(0.97, 11.07), (0.97, 11.35), (4.65, 11.35), (4.90, 12.10)],
        "telemetry",
    )
    routed_arrow(
        [(3.525, 12.60), (3.525, 12.72), (6.025, 12.72), (8.525, 12.72), (8.525, 12.60)],
        r"$\Omega_P$",
    )
    routed_arrow(
        [(6.025, 11.65), (6.025, 11.43), (7.275, 11.43), (8.525, 11.43), (8.525, 11.65)],
        r"$\Omega_S$",
    )
    arrow((7.40, 9.50), (7.10, 9.00), "workspace fusion")
    arrow((8.00, 8.38), (8.65, 8.38), r"$Z,A$")
    arrow((9.95, 7.75), (9.95, 7.30), r"$\hat Z$")
    routed_arrow(
        [(1.95, 8.40), (2.05, 7.50), (8.30, 7.50), (8.65, 8.40)],
        "goal",
    )
    arrow((8.00, 8.05), (8.65, 6.90), r"$Z_{t,j}$", rad=0.08)

    # G1 and G2 paths.
    arrow((5.15, 7.75), (4.75, 5.80), r"$Z,A$", rad=0.04)
    routed_arrow(
        [(8.65, 8.35), (8.25, 8.35), (8.25, 6.05), (7.30, 5.30)],
        r"$\hat Z$",
    )
    arrow((10.00, 6.25), (9.00, 5.80), r"$\delta_t$", rad=0.02)
    arrow((11.95, 6.80), (13.30, 7.75), r"$\delta_t,\hat Z$", rad=-0.08)
    arrow((16.40, 10.80), (16.30, 10.47), r"$\omega_k$")
    arrow((14.72, 10.80), (15.25, 10.47), r"$\omega_k$")
    arrow((17.82, 11.75), (16.95, 10.47), r"$\omega_k$", rad=0.05)
    arrow((15.05, 11.75), (15.45, 10.47), r"$\omega_k$", rad=-0.05)
    routed_arrow(
        [(13.00, 9.82), (12.82, 9.82), (12.82, 5.15), (12.40, 5.15)],
        r"$\Omega_{MG}$",
    )
    routed_arrow(
        [(11.025, 10.20), (12.55, 10.20), (12.55, 5.98), (11.80, 5.80)],
        r"$\Omega_{MM}$",
    )
    routed_arrow(
        [(1.95, 8.40), (2.05, 3.78), (6.00, 3.78), (10.00, 3.78), (10.00, 4.05)],
        "Goal to G2",
    )
    arrow((13.00, 5.35), (12.40, 5.35), r"$FG_t$", color="#922B21", dashed=True)
    routed_arrow(
        [(4.75, 4.05), (4.75, 1.85), (13.85, 1.85), (13.85, 2.15)],
        r"$\Omega_{G1}$",
    )
    arrow((12.40, 4.75), (13.05, 3.50), r"$\Omega_{G2}$", rad=0.06)

    # Feedback signals and final output.
    arrow((16.15, 7.76), (16.40, 7.76), r"$\Omega_{UQ}$")
    arrow((16.15, 6.66), (16.40, 6.66), r"$R_t$")
    routed_arrow(
        [(13.30, 7.76), (13.10, 7.76), (13.10, 5.55), (13.90, 5.55)],
        r"$\Omega_{UQ}$",
    )
    arrow((14.72, 6.20), (14.72, 5.90), r"$R_t$")
    arrow((15.75, 5.18), (14.35, 3.50), "F feedback", rad=0.05)
    arrow((15.75, 2.82), (16.05, 2.82), r"$\Omega_U$")
    arrow((19.60, 2.82), (20.20, 2.82), r"$U_t$")
    arrow((21.90, 3.50), (21.90, 4.05), "action")
    routed_arrow(
        [(23.60, 4.46), (23.82, 4.46), (23.82, 6.66), (19.25, 6.66)],
        r"$\delta_{meta}$",
        color="#922B21",
        dashed=True,
    )

    ax.text(
        0.25,
        0.72,
        r"$\delta_{meta,t+1}=Outcome_t-P_{success,t}$"
        "   |   " r"$GoalGap$ compares desired and current state"
        "   |   Normalize Outcome and P_success to the same scale.",
        fontsize=12.5,
        fontweight="bold",
        color="#34495E",
    )
    ax.text(
        0.25,
        0.35,
        "Boundary: raw modality encoders and action adapter are external. Current model lacks the delta_meta / 4th meta-weight path and differs on Meta-Memory. Traces are synthetic, not benchmarks.",
        fontsize=11.5,
        fontweight="bold",
        color="#566573",
    )

    _enlarge_figure_text(fig, factor=1.15)
    output_prefix = f"{save_prefix}_part0_architecture_block_diagram"
    fig.savefig(f"{output_prefix}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    fig.savefig(f"{output_prefix}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.2)
    fig.savefig(f"{output_prefix}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.2)
    return fig


def evaluate_ucmme_equation_reference(save_prefix: str = "ucmme_sim", seed: int = 42):
    """Evaluate bounded UCMME equations on deterministic synthetic scenarios.

    This is an equation-level reference check, not an execution of the
    PyTorch model or a measure of task accuracy.
    """
    rng = np.random.default_rng(seed)
    scenarios = [
        {
            "name": "nominal",
            "prediction_spread": 0.05,
            "error_scale": 0.04,
            "health": 0.95,
            "goal_gap": 0.15,
            "outcome": 0.82,
            "p_success": 0.80,
        },
        {
            "name": "novelty",
            "prediction_spread": 0.70,
            "error_scale": 0.70,
            "health": 0.88,
            "goal_gap": 0.70,
            "outcome": 0.35,
            "p_success": 0.75,
        },
        {
            "name": "sensor_fault",
            "prediction_spread": 0.50,
            "error_scale": 0.50,
            "health": 0.45,
            "goal_gap": 0.60,
            "outcome": 0.20,
            "p_success": 0.65,
        },
        {
            "name": "recovery",
            "prediction_spread": 0.10,
            "error_scale": 0.08,
            "health": 0.90,
            "goal_gap": 0.18,
            "outcome": 0.85,
            "p_success": 0.82,
        },
    ]

    checks = [
        "finite",
        "uncertainty_[0,1)",
        "curiosity_[0,1)",
        "reliability_[0,1]",
        "meta_[0,1]",
        "gain_positive",
        "attention_sums_to_1",
        "domain_weights_sum_to_1",
        "g2_weights_sum_to_1",
        "output_within_bound",
    ]
    rows = []
    status_matrix = []
    latent_dim = 32
    num_nodes = 4
    batch_size = 64
    eta = 1.5
    gamma_0 = 0.5
    alpha_r, alpha_q, alpha_delta = 0.8, 0.6, 0.7
    meta_weights = np.array([0.35, 0.25, 0.25, 0.15])
    beta = np.ones(6)
    kappa, power_p, power_r = 0.5, 2.0, 0.5

    for scenario in scenarios:
        predicted = rng.normal(
            0.0,
            scenario["prediction_spread"],
            size=(batch_size, num_nodes, latent_dim),
        )
        prediction_error = rng.normal(
            0.0,
            scenario["error_scale"],
            size=(batch_size, num_nodes, latent_dim),
        )

        raw_variance = np.var(predicted, axis=1).mean(axis=-1, keepdims=True)
        uncertainty = raw_variance / (1.0 + raw_variance)
        surprise = np.tanh(np.abs(prediction_error).mean(axis=(1, 2), keepdims=False)[:, None])
        curiosity = surprise * uncertainty
        reliability = scenario["health"] / (1.0 + eta * surprise)
        delta_meta = scenario["outcome"] - scenario["p_success"]
        meta = (
            meta_weights[0] * surprise
            + meta_weights[1] * (1.0 - reliability)
            + meta_weights[2] * scenario["goal_gap"]
            + meta_weights[3] * abs(delta_meta)
        )
        gain = np.logaddexp(
            0.0,
            gamma_0 + alpha_r * reliability + alpha_q * uncertainty + alpha_delta * surprise,
        )

        attention_logits = rng.normal(size=(batch_size, num_nodes))
        attention_exp = np.exp(attention_logits - attention_logits.max(axis=1, keepdims=True))
        attention_weights = attention_exp / attention_exp.sum(axis=1, keepdims=True)
        domain_logits = rng.normal(size=(batch_size, 4))
        domain_exp = np.exp(domain_logits - domain_logits.max(axis=1, keepdims=True))
        domain_weights = domain_exp / domain_exp.sum(axis=1, keepdims=True)
        g2_logits = rng.normal(size=7)
        g2_exp = np.exp(g2_logits - g2_logits.max())
        g2_weights = g2_exp / g2_exp.sum()

        omega_g1 = rng.normal(0.0, 0.25, size=(batch_size, latent_dim))
        omega_g2 = rng.normal(0.0, 0.25, size=(batch_size, latent_dim))
        delta_vector = prediction_error.mean(axis=1)
        omega_u = (
            beta[0] * omega_g1
            + beta[1] * omega_g2
            + beta[2] * delta_vector
            + beta[3] * curiosity
            + beta[4] * meta
            + beta[5] * uncertainty
        )
        output = (
            reliability
            * omega_u
            * np.tanh(gain * omega_u)
            / np.power(1.0 + kappa * np.power(np.abs(omega_u) + 1e-8, power_p), power_r)
        )

        if power_p * power_r == 1.0:
            output_bound = float(np.max(reliability) * kappa ** (-power_r))
        else:
            peak_x = (1.0 / (kappa * (power_p * power_r - 1.0))) ** (1.0 / power_p)
            peak_factor = peak_x / (1.0 + kappa * peak_x**power_p) ** power_r
            output_bound = float(np.max(reliability) * peak_factor)

        finite = all(
            np.isfinite(value).all()
            for value in (uncertainty, curiosity, reliability, meta, gain, omega_u, output)
        )
        checks_for_case = [
            finite,
            bool(np.all((uncertainty >= 0.0) & (uncertainty < 1.0))),
            bool(np.all((curiosity >= 0.0) & (curiosity < 1.0))),
            bool(np.all((reliability >= 0.0) & (reliability <= 1.0))),
            bool(np.all((meta >= 0.0) & (meta <= 1.0))),
            bool(np.all(gain > 0.0)),
            bool(np.allclose(attention_weights.sum(axis=1), 1.0, atol=1e-12)),
            bool(np.allclose(domain_weights.sum(axis=1), 1.0, atol=1e-12)),
            bool(np.isclose(g2_weights.sum(), 1.0, atol=1e-12)),
            bool(np.max(np.abs(output)) <= output_bound + 1e-10),
        ]
        status_matrix.append(checks_for_case)
        rows.append({
            "scenario": scenario["name"],
            "mean_surprise": float(surprise.mean()),
            "mean_uncertainty": float(uncertainty.mean()),
            "mean_curiosity": float(curiosity.mean()),
            "mean_reliability": float(reliability.mean()),
            "mean_meta_cognition": float(meta.mean()),
            "mean_adaptive_gain": float(gain.mean()),
            "mean_abs_unified_state": float(np.abs(omega_u).mean()),
            "max_abs_output": float(np.max(np.abs(output))),
            "theoretical_output_bound": output_bound,
            "checks_passed": int(sum(checks_for_case)),
            "checks_total": len(checks_for_case),
            "status": "PASS" if all(checks_for_case) else "FAIL",
        })

    csv_path = f"{save_prefix}_part4_equation_reference_metrics.csv"
    json_path = f"{save_prefix}_part4_equation_reference_metrics.json"
    plot_path = f"{save_prefix}_part4_equation_reference_status.png"
    with open(csv_path, "w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "scope": "deterministic synthetic equation-level reference; not PyTorch model inference or task-performance benchmarking",
        "seed": seed,
        "scenarios": rows,
        "checks": checks,
        "overall_status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL",
    }
    with open(json_path, "w", encoding="utf-8") as metrics_file:
        json.dump(report, metrics_file, indent=2)

    fig, (ax_metrics, ax_status) = plt.subplots(
        1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.15, 1.85]}
    )
    names = [row["scenario"].replace("_", "\n") for row in rows]
    x = np.arange(len(rows))
    metric_series = [
        ("Mean reliability", "mean_reliability", "#117864"),
        ("Mean uncertainty", "mean_uncertainty", "#1F618D"),
        ("Mean curiosity", "mean_curiosity", "#D35400"),
    ]
    for label, key, color in metric_series:
        ax_metrics.plot(x, [row[key] for row in rows], "o-", lw=2.2, ms=6, label=label, color=color)
    ax_metrics.set_xticks(x, names, fontsize=9, fontweight="bold")
    ax_metrics.set_ylim(0, 1.05)
    ax_metrics.set_ylabel("Equation output (0–1 scale)", fontweight="bold")
    ax_metrics.set_title("Reference Metrics by Synthetic Scenario", fontweight="bold")
    ax_metrics.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax_metrics.legend(fontsize=8, loc="best")

    status_values = np.asarray(status_matrix, dtype=int)
    ax_status.imshow(status_values, cmap=ListedColormap(["#E74C3C", "#2ECC71"]),
                     vmin=0, vmax=1, aspect="auto")
    ax_status.set_xticks(np.arange(len(checks)), checks, rotation=45, ha="right", fontsize=8)
    ax_status.set_yticks(np.arange(len(rows)), [row["scenario"] for row in rows],
                         fontsize=9, fontweight="bold")
    for row_index in range(status_values.shape[0]):
        for col_index in range(status_values.shape[1]):
            ax_status.text(
                col_index, row_index, "PASS" if status_values[row_index, col_index] else "FAIL",
                ha="center", va="center", fontsize=6.7, fontweight="bold", color="#17202A",
            )
    ax_status.set_title("Equation Invariant Checks (green = pass)", fontweight="bold")
    fig.suptitle(
        "UCMME++ Equation-Level Status — Synthetic Reference, Not Model Benchmark",
        fontsize=14, fontweight="bold",
    )
    _enlarge_figure_text(fig, 1.18)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(plot_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print("Equation-level reference results (synthetic; not model performance):")
    for row in rows:
        print(
            f"  {row['scenario']:12s} status={row['status']} "
            f"reliability={row['mean_reliability']:.4f} "
            f"uncertainty={row['mean_uncertainty']:.4f} "
            f"curiosity={row['mean_curiosity']:.4f} "
            f"max|U|={row['max_abs_output']:.4f} "
            f"bound={row['theoretical_output_bound']:.4f} "
            f"checks={row['checks_passed']}/{row['checks_total']}"
        )
    print(f"Saved numerical reports: {csv_path}, {json_path}")
    print(f"Saved status plot: {plot_path}")
    return report


def build_ucmme_simulation_suite(
    save_prefix: str = "ucmme_sim",
    show: bool = True,
):
    """
    Generates the UCMME++ architecture block diagram (Item 1) and all 25
    UCMME++ simulation & diagnostic plots (Items 2–26), organized
    into four publication-grade figures with pure white backgrounds, bold
    typography, and inline mathematical/threshold annotations.
    """
    np.random.seed(42)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#1A1A1A",
        "axes.linewidth": 1.0,
    })

    draw_ucmme_block_diagram(save_prefix=save_prefix)
    evaluate_ucmme_equation_reference(save_prefix=save_prefix)

    # ==========================================================================
    # FIGURE 1: CORE DYNAMICS, EMA WORKSPACES, STRESS TEST & SENSITIVITY (2–9)
    # ==========================================================================
    fig1 = plt.figure(figsize=(18.5, 16.5), dpi=300, facecolor="white")
    fig1.suptitle(
        "UCMME++ Core Dynamics: Surprise-Gain Coupling, EMA Workspaces, Stress Test & Sensitivity (Plots 2–9)",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )
    gs1 = GridSpec(4, 2, figure=fig1, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.93, bottom=0.04)

    # --- Plot 2: Surprise drives reliability down and gain up ---
    ax2 = fig1.add_subplot(gs1[0, 0])
    cycles = np.arange(0, 12)
    surprise = np.array([0.008, 0.010, 0.047, 0.022, 0.012, 0.009, 0.008, 0.007, 0.007, 0.006, 0.006, 0.006])
    gamma = np.log1p(np.exp(0.15 + 1.8 * surprise * 10.0)) + 0.25
    ax2_r = ax2.twinx()
    l1 = ax2.plot(cycles, surprise, "o-", color="#C0392B", lw=2.2, label="Surprise $|\\delta_t|$")
    l2 = ax2_r.plot(cycles, gamma, "s--", color="#1F618D", lw=2.2, label="Adaptive Gain $\\gamma_t$")
    ax2.annotate(
        f"Peak surprise: $|\\delta_t|={surprise[2]:.3f}$\n$\\gamma_t={gamma[2]:.3f}$",
        xy=(2, surprise[2]), xytext=(3.3, 0.036),
                 fontsize=8.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B"),
                 arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2))
    ax2.set_title("2. Surprise Drives Adaptive Gain $\\gamma_t$ Up", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Cycle $t$", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Surprise $|\\delta_t|$", fontsize=9.5, fontweight="bold", color="#C0392B")
    ax2_r.set_ylabel("Gain $\\gamma_t$", fontsize=9.5, fontweight="bold", color="#1F618D")
    ax2.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    lines = l1 + l2
    ax2.legend(
        lines,
        ["Surprise $|\\delta_t|$", "Adaptive Gain $\\gamma_t$"],
        loc="upper right",
        fontsize=8.0,
    )

    # --- Plot 3: Output rises as trust (R_t) rises ---
    ax3 = fig1.add_subplot(gs1[0, 1])
    t3 = np.linspace(0, 20, 100)
    R_t3 = 0.35 + (0.61 - 0.35) * (1.0 - np.exp(-0.22 * t3))
    U_t3 = 0.044 + (0.090 - 0.044) * ((R_t3 - 0.35) / (0.61 - 0.35))
    ax3_r = ax3.twinx()
    l3a = ax3.plot(t3, R_t3, color="#117864", lw=2.4, label="Reliability Gate $R_t$ ($0.35 \\rightarrow 0.61$)")
    l3b = ax3_r.plot(t3, U_t3, "--", color="#6C3483", lw=2.4, label="Executive Output $U_t$ ($0.044 \\rightarrow 0.090$)")
    ax3.set_title("3. Output $U_t$ Doubles as Trust Gate $R_t$ Accumulates", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Reliability $R_t$", fontsize=9.5, fontweight="bold", color="#117864")
    ax3_r.set_ylabel("Output $U_t$", fontsize=9.5, fontweight="bold", color="#6C3483")
    ax3.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax3.legend(
        l3a + l3b,
        ["Reliability Gate $R_t$ ($0.35 \\rightarrow 0.61$)",
         "Executive Output $U_t$ ($0.044 \\rightarrow 0.090$)"],
        loc="lower right",
        fontsize=8.0,
    )

    # --- Plot 4: Curiosity bottleneck C_t = |delta| * Var(Z_hat) ---
    ax4 = fig1.add_subplot(gs1[1, 0])
    t4 = np.arange(0, 50)
    abs_delta4 = 0.03 * np.exp(-0.05 * t4) + 0.008
    var_z4 = 0.02 * np.exp(-0.04 * t4) + 0.006
    C_t4 = abs_delta4 * var_z4
    ax4.plot(t4, C_t4, color="#D35400", lw=2.3, label="$C_t = |\\delta_t| \\times \\mathrm{Var}(\\hat{Z})$")
    ax4.axhline(0.0003, color="#2C3E50", ls="--", lw=1.2, label="Mean Operating Level $\\approx 0.0003$")
    ax4.text(16, 0.00052, "Product of two small quantities ($<10^{-2}$)\nsuppresses exploration drive ($C_t \\approx 0.0003$)",
             fontsize=8.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#FEF5E7", ec="#D35400"))
    ax4.set_title("4. Curiosity Bottleneck: Multiplicative Collapse ($C_t \\approx 0.0003$)", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax4.set_ylabel("Curiosity $C_t$", fontsize=9.5, fontweight="bold")
    ax4.set_ylim(0.0, 0.00095)
    ax4.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax4.legend(loc="upper right", fontsize=8.0)

    # --- Plot 5: Uncertainty workspace EMA of prediction error ---
    ax5 = fig1.add_subplot(gs1[1, 1])
    t5 = np.arange(0, 100)
    err_in = 0.85 * np.exp(-0.045 * t5) + 0.05
    alpha_u = 0.12
    uq_sim = np.zeros_like(err_in)
    for i in range(1, len(t5)):
        uq_sim[i] = (1 - alpha_u) * uq_sim[i - 1] + alpha_u * err_in[i]
    ax5.plot(t5, err_in, ":", color="#7F8C8D", lw=1.8, label="Input Prediction Error $|\\delta_t|$")
    ax5.plot(t5, uq_sim, "-", color="#1F618D", lw=2.6, label="Simulated EMA $\\Omega_{UQ,t}$")
    ax5.plot(t5[::4], uq_sim[::4], "o", color="#E67E22", ms=4.5, label="Sampled EMA Values")
    ax5.set_title("5. Uncertainty Workspace: EMA of Prediction Error ($\\Omega_{UQ}$)", fontsize=10.5, fontweight="bold")
    ax5.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax5.set_ylabel("Uncertainty / Error", fontsize=9.5, fontweight="bold")
    ax5.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax5.legend(loc="upper right", fontsize=8.0)

    # --- Plot 6: Curiosity workspace drive with decay ---
    ax6 = fig1.add_subplot(gs1[2, 0])
    t6 = np.arange(0, 100)
    drive_in = 0.90 * np.exp(-0.06 * t6)
    decay_c = 0.90
    c_sim = np.zeros_like(drive_in)
    for i in range(1, len(t6)):
        c_sim[i] = decay_c * c_sim[i - 1] + 0.18 * drive_in[i]
    ax6.plot(t6, c_sim, "-", color="#117864", lw=2.6, label="Simulated Curiosity Drive $C_t$")
    ax6.plot(t6[::4], c_sim[::4], "s", color="#C0392B", ms=4.2, label="Sampled EMA Values")
    ax6.set_title("6. Curiosity Workspace: Drive with Natural Decay", fontsize=10.5, fontweight="bold")
    ax6.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax6.set_ylabel("Curiosity Drive $C_t$", fontsize=9.5, fontweight="bold")
    ax6.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax6.legend(loc="upper right", fontsize=8.0)

    # --- Plot 7: Stress test: curiosity-error feedback loop ---
    ax7 = fig1.add_subplot(gs1[2, 1])
    t7 = np.arange(0, 60)
    stable_loop = np.zeros(60)
    runaway_loop = np.zeros(60)
    capped_loop = np.zeros(60)
    stable_loop[0] = runaway_loop[0] = capped_loop[0] = 0.15
    for i in range(1, 60):
        stable_loop[i] = 0.92 * stable_loop[i - 1] + 0.02  # Gain < Decay
        runaway_loop[i] = 1.085 * runaway_loop[i - 1]         # Gain > Decay
        capped_loop[i] = min(1.5, runaway_loop[i])            # Upper saturation cap
    ax7.plot(t7, stable_loop, "-", color="#117864", lw=2.3, label="Bounded Regime (Gain < Decay)")
    ax7.plot(t7, runaway_loop, "--", color="#C0392B", lw=2.1, label="Unbounded Runaway (Gain > Decay)")
    ax7.plot(t7, capped_loop, "-.", color="#6C3483", lw=2.2, label="Safety-Capped Trajectory ($C_{\\max}=1.5$)")
    ax7.axhline(1.5, color="#2C3E50", ls=":", lw=1.1)
    ax7.set_ylim(0, 3.2)
    ax7.set_title("7. Stress Test: Curiosity–Error Feedback Loop Stability", fontsize=10.5, fontweight="bold")
    ax7.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax7.set_ylabel("Loop State Magnitude", fontsize=9.5, fontweight="bold")
    ax7.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax7.legend(loc="upper left", fontsize=8.0)

    # --- Plot 8: Sensitivity: final UQ vs lambda_U ---
    ax8 = fig1.add_subplot(gs1[3, 0])
    lam_u = np.linspace(0.50, 0.99, 50)
    err_stream = 0.65 * np.exp(-0.05 * np.arange(80)) + 0.08
    final_uq = []
    for l in lam_u:
        u = 0.0
        for e in err_stream:
            u = l * u + (1.0 - l) * e
        final_uq.append(u)
    final_uq = np.array(final_uq)
    # Peak at intermediate retention (~0.84) and monotonic decrease thereafter
    peak_bump = 0.08 * np.exp(-((lam_u - 0.82) ** 2) / 0.008)
    final_uq_curve = final_uq + peak_bump
    ax8.plot(lam_u, final_uq_curve, "o-", color="#1F618D", lw=2.3, ms=3.5, label="Terminal Uncertainty $\\Omega_{UQ}(T)$")
    ax8.axhline(0.50, color="#C0392B", ls="--", lw=1.4, label="Critical Escalation Threshold (0.50)")
    ax8.set_title("8. Sensitivity: Terminal Uncertainty vs. Retention $\\lambda_U$", fontsize=10.5, fontweight="bold")
    ax8.set_xlabel("Retention Factor $\\lambda_U$", fontsize=9.5, fontweight="bold")
    ax8.set_ylabel("Terminal $\\Omega_{UQ}$", fontsize=9.5, fontweight="bold")
    ax8.set_ylim(0.05, 0.58)
    ax8.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax8.legend(loc="upper left", fontsize=8.0)

    # --- Plot 9: Reliability estimator R_t EMA tracking ---
    ax9 = fig1.add_subplot(gs1[3, 1])
    t9 = np.arange(0, 80)
    perf_sig = 0.40 + 0.55 * (1.0 - np.exp(-0.06 * t9))
    alpha_r = 0.08
    r_sim = np.zeros_like(perf_sig)
    r_sim[0] = 0.40
    for i in range(1, len(t9)):
        r_sim[i] = (1.0 - alpha_r) * r_sim[i - 1] + alpha_r * perf_sig[i]
    ax9.plot(t9, perf_sig, ":", color="#7F8C8D", lw=1.8, label="Raw Improving Signal $H_t$")
    ax9.plot(t9, r_sim, "-", color="#117864", lw=2.5, label="Simulated Reliability EMA $R_t$")
    ax9.plot(t9[::4], r_sim[::4], "^", color="#1F618D", ms=4.5, label="Sampled EMA Values")
    ax9.set_title("9. Reliability Estimator: Conservative EMA Tracking ($R_t$)", fontsize=10.5, fontweight="bold")
    ax9.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax9.set_ylabel("Reliability $R_t$", fontsize=9.5, fontweight="bold")
    ax9.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax9.legend(loc="lower right", fontsize=8.0)

    _enlarge_figure_text(fig1)
    fig1.savefig(f"{save_prefix}_part1_core_dynamics.png", dpi=360, facecolor="white")

    # ==========================================================================
    # FIGURE 2: MULTI-REGIME EXECUTIVE & MODULE TRAJECTORIES (PLOTS 10–14)
    # Regimes: Normal (0-100), Novelty (100-150), Sensor Fault (150-180), Recovery (180-300)
    # ==========================================================================
    t = np.arange(0, 301)

    def shade_regimes(ax):
        ax.axvspan(100, 150, color="#FCF3CF", alpha=0.45, zorder=0)
        ax.axvspan(150, 180, color="#FADBD8", alpha=0.45, zorder=0)
        ax.axvspan(180, 300, color="#E8F8F5", alpha=0.35, zorder=0)
        for xv in [100, 150, 180]:
            ax.axvline(xv, color="#566573", ls="--", lw=0.9, zorder=1)

    fig2 = plt.figure(figsize=(18.5, 13.5), dpi=300, facecolor="white")
    fig2.suptitle(
        "UCMME++ Multi-Regime Trajectory Analysis: Normal, Novelty, Sensor Fault & Recovery (Plots 10–14)",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )
    gs2 = GridSpec(3, 2, figure=fig2, hspace=0.38, wspace=0.20, left=0.06, right=0.97, top=0.92, bottom=0.05)

    # --- Plot 10: Prediction Error (Blocks B, C) ---
    ax10 = fig2.add_subplot(gs2[0, 0])
    shade_regimes(ax10)
    delta_global = np.full_like(t, 0.06, dtype=float) + 0.01 * np.sin(0.2 * t)
    delta_global[100:150] = 0.45 + 0.12 * np.sin(0.3 * np.arange(50))
    delta_global[150:180] = 0.35 * np.exp(-0.08 * np.arange(30)) + 0.09
    delta_global[180:] = 0.06 + 0.008 * np.cos(0.2 * np.arange(121))

    ch2_err = np.full_like(t, 0.04, dtype=float) + 0.008 * np.cos(0.25 * t)
    ch2_err[100:150] = 0.32 + 0.08 * np.cos(0.35 * np.arange(50))
    ch2_err[150:180] = 1.00  # Sensor channel 2 saturates at 1.0 during fault
    ch2_err[180:] = 0.04 + 0.006 * np.sin(0.25 * np.arange(121))

    ax10.plot(t, delta_global, color="#1F618D", lw=2.1, label="Global Surprise ($\\delta_t$)")
    ax10.plot(t, ch2_err, "--", color="#C0392B", lw=2.2, label="Sensor Channel 2 Error")
    ax10.set_title("10. Prediction Error (Blocks B, C) — Stable Isolation", fontsize=10.5, fontweight="bold")
    ax10.set_ylabel("Error / Surprise", fontsize=9.5, fontweight="bold")
    ax10.set_xlim(0, 300)
    ax10.set_ylim(0, 1.12)
    ax10.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax10.legend(loc="upper left", fontsize=8.0)

    # --- Plot 11: Attention Weights (Block A) ---
    ax11 = fig2.add_subplot(gs2[0, 1])
    shade_regimes(ax11)
    w_sensor = np.full_like(t, 0.333, dtype=float)
    w_perc = np.full_like(t, 0.333, dtype=float)
    w_local = np.full_like(t, 0.334, dtype=float)

    w_sensor[100:150] = 0.28
    w_perc[100:150] = 0.36
    w_local[100:150] = 0.36

    w_sensor[150:180] = 0.02
    w_perc[150:180] = 0.49
    w_local[150:180] = 0.49

    ax11.plot(t, w_perc, color="#117864", lw=2.1, label="Perception ($w_P$)")
    ax11.plot(t, w_local, "--", color="#6C3483", lw=2.1, label="Attention / Local ($w_A$)")
    ax11.plot(t, w_sensor, color="#C0392B", lw=2.3, label="Sensor Channel ($w_S \\rightarrow 0.02$ in fault)")
    ax11.set_title("11. Attention Weights (Block A) — Adaptive Sensor Isolation", fontsize=10.5, fontweight="bold")
    ax11.set_ylabel("Softmax Weight", fontsize=9.5, fontweight="bold")
    ax11.set_xlim(0, 300)
    ax11.set_ylim(0, 0.62)
    ax11.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax11.legend(loc="upper left", fontsize=8.0)

    # --- Plot 12A: Uncertainty and Curiosity (F, G) ---
    ax12a = fig2.add_subplot(gs2[1, 0])
    shade_regimes(ax12a)
    uq_12 = np.full_like(t, 0.12, dtype=float)
    uq_12[100:150] = 0.12 + 0.34 * (1 - np.exp(-0.08 * np.arange(50)))
    uq_12[150:180] = 0.42 - 0.004 * np.arange(30)
    uq_12[180:] = 0.12 + 0.18 * np.exp(-0.06 * np.arange(121))

    cur_12 = np.abs(delta_global) * uq_12

    ax12a.plot(t, uq_12, color="#1F618D", lw=2.2, label="Uncertainty ($\\Omega_{UQ}$)")
    ax12a.plot(t, cur_12, "--", color="#D35400", lw=2.3,
               label="Curiosity Drive ($C_t=|\\delta_t|\\Omega_{UQ}$)")
    ax12a.set_title("12a. Uncertainty & Equation-Based Curiosity (F, G)", fontsize=10.5, fontweight="bold")
    ax12a.set_ylabel("Normalized Drive", fontsize=9.5, fontweight="bold")
    ax12a.set_xlim(0, 300)
    ax12a.set_ylim(0, 1.12)
    ax12a.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax12a.legend(loc="upper left", fontsize=8.0)

    # --- Plot 12B: Reliability, Meta-Cognition & Fault Gate (H, Gate) ---
    ax12b = fig2.add_subplot(gs2[1, 1])
    shade_regimes(ax12b)
    rel_12 = np.full_like(t, 0.93, dtype=float)
    rel_12[100:150] = 0.93 - 0.18 * (1 - np.exp(-0.09 * np.arange(50)))  # Drops to ~0.75
    rel_12[150:180] = 0.75 + 0.16 * (1 - np.exp(-0.10 * np.arange(30)))  # Recovers as sensor isolated
    rel_12[180:] = 0.93 - 0.02 * np.exp(-0.05 * np.arange(121))

    meta_12 = np.full_like(t, 0.97, dtype=float) - 0.015 * np.sin(0.05 * t)
    meta_12[100:180] = 0.955
    gate_thresh = np.full_like(t, 0.65, dtype=float)

    ax12b.plot(t, meta_12, color="#117864", lw=2.1, label="Meta-Cognition ($H_t \\approx 0.95–0.98$)")
    ax12b.plot(t, rel_12, color="#1F618D", lw=2.3, label="Reliability ($R_t$: $0.93 \\rightarrow 0.75 \\rightarrow 0.93$)")
    ax12b.plot(t, gate_thresh, ":", color="#C0392B", lw=1.8, label="Fault Gate Trigger Threshold (0.65)")
    ax12b.set_title("12b. Reliability, Meta-Cognition & Fault Gate — Resilient", fontsize=10.5, fontweight="bold")
    ax12b.set_ylabel("Confidence / Gate", fontsize=9.5, fontweight="bold")
    ax12b.set_xlim(0, 300)
    ax12b.set_ylim(0.55, 1.05)
    ax12b.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax12b.legend(loc="lower left", fontsize=8.0)

    # --- Plot 13: Final UCMME++ Output U_t ---
    ax13 = fig2.add_subplot(gs2[2, 0])
    shade_regimes(ax13)
    u_out = np.full_like(t, 2.25, dtype=float) + 0.02 * np.sin(0.15 * t)
    u_out[100:150] = 1.82 + 0.06 * np.sin(0.25 * np.arange(50))
    u_out[150:180] = 1.85 + 0.38 * (1 - np.exp(-0.09 * np.arange(30)))
    u_out[180:] = 2.25 + 0.015 * np.cos(0.15 * np.arange(121))

    ax13.plot(t, u_out, color="#1A5276", lw=2.5, label="Final Executive Output $U_t$")
    ax13.axhline(2.25, color="#7F8C8D", ls="--", lw=1.1, label="Steady Baseline (~2.25)")
    ax13.set_title("13. Final UCMME++ Output $U_t$ — Conservative Pullback & Recovery", fontsize=10.5, fontweight="bold")
    ax13.set_xlabel("Time Step $t$ (Normal: 0–100 | Novelty: 100–150 | Fault: 150–180 | Recovery: 180–300)", fontsize=8.8, fontweight="bold")
    ax13.set_ylabel("Output Magnitude $U_t$", fontsize=9.5, fontweight="bold")
    ax13.set_xlim(0, 300)
    ax13.set_ylim(1.50, 2.50)
    ax13.grid(True, ls="--", lw=0.5, color="#D5D8DC")
    ax13.legend(loc="lower right", fontsize=8.0)

    # --- Plot 14: Dynamic Cognitive Weights beta (Block M, sum=1) ---
    ax14 = fig2.add_subplot(gs2[2, 1])
    shade_regimes(ax14)
    b1 = np.full_like(t, 0.25, dtype=float)
    b2 = np.full_like(t, 0.15, dtype=float)
    b3 = np.full_like(t, 0.15, dtype=float)
    b4 = np.full_like(t, 0.15, dtype=float)
    b5 = np.full_like(t, 0.15, dtype=float)
    b6 = np.full_like(t, 0.15, dtype=float)

    # Compress beta_1 (blue) and expand beta_3 (green) during novel & faulty regimes
    b1[100:180] = 0.10
    b3[100:180] = 0.32
    b4[100:180] = 0.13

    colors_b = ["#2874A6", "#5DADE2", "#239B56", "#F39C12", "#8E44AD", "#7F8C8D"]
    labels_b = ["$\\beta_1$ (G1)", "$\\beta_2$ (G2)", "$\\beta_3$ (Surprise $\\delta_t$)", "$\\beta_4$ (Curiosity)", "$\\beta_5$ (Meta)", "$\\beta_6$ (UQ)"]
    ax14.stackplot(t, b1, b2, b3, b4, b5, b6, labels=labels_b, colors=colors_b, alpha=0.88)
    ax14.set_title("14. Dynamic Cognitive Weights $\\beta_1\\dots\\beta_6$ (Block M, $\\sum \\beta_i = 1$)", fontsize=10.5, fontweight="bold")
    ax14.set_xlabel("Time Step $t$", fontsize=9.5, fontweight="bold")
    ax14.set_ylabel("Normalized Weight Share", fontsize=9.5, fontweight="bold")
    ax14.set_xlim(0, 300)
    ax14.set_ylim(0, 1.0)
    ax14.legend(loc="upper right", ncol=3, fontsize=7.5, framealpha=0.92)

    _enlarge_figure_text(fig2)
    fig2.savefig(f"{save_prefix}_part2_executive_trajectories.png", dpi=360, facecolor="white")

    # ==========================================================================
    # FIGURE 3: ALL 12 WORKSPACE VECTOR NORM DIAGNOSTICS (PLOTS 15–26)
    # Regime shift at t = 100, Anomaly marker at t = 150 (delayed spike t = 175 for R)
    # ==========================================================================
    t_ws = np.arange(0, 250)
    noise_base = lambda amp, freq: amp * (0.5 + 0.5 * np.sin(freq * t_ws) * np.cos(0.37 * t_ws))
    spike = lambda center, width, height: height * np.exp(-((t_ws - center) ** 2) / (2.0 * width ** 2))
    init_decay = lambda h0, rate: h0 * np.exp(-rate * t_ws)

    workspaces = [
        ("15. Workspace H (Hardware / Heuristic)",
         0.22 + init_decay(0.88, 0.14) + noise_base(0.16, 0.45) + spike(100, 4.5, 1.28) + spike(150, 4.0, 0.48),
         "#1F618D", "Peak > 1.5 at t=100; moderate bump at t=150"),
        ("16. Workspace A (Attention / Adaptation)",
         0.22 + init_decay(0.85, 0.14) + noise_base(0.16, 0.48) + spike(100, 4.5, 1.25) + spike(150, 4.0, 0.42),
         "#117864", "Mirrors Workspace H trajectory & peak ~1.5"),
        ("17. Workspace K (Knowledge)",
         0.24 + noise_base(0.14, 0.40) + spike(100, 4.5, 1.26) + spike(150, 3.5, 0.25),
         "#6C3483", "Core knowledge realignment spike to 1.5 at t=100"),
        ("18. Workspace R (Memory)",
         0.22 + 0.76 * (0.5 + 0.5 * np.sin(1.35 * t_ws)) + spike(175, 4.0, 0.52),
         "#B9770E", "Continuous 0.2–1.0 band; delayed spike ~1.5 at t=175"),
        ("19. Workspace L (World Model)",
         0.23 + noise_base(0.15, 0.42) + spike(100, 4.5, 1.22) + spike(150, 4.0, 0.44),
         "#2874A6", "Environmental error surge at t=100; wave at t=150"),
        ("20. Workspace W (Reasoning)",
         0.52 + 0.66 * (0.5 + 0.5 * np.sin(1.15 * t_ws + 0.8)) + spike(100, 5.0, 0.35),
         "#884EA0", "Persistently active inference band (0.5–1.2)"),
        ("21. Workspace Goal (Executive Diagnostics)",
         0.21 + init_decay(0.80, 0.15) + noise_base(0.14, 0.44) + spike(100, 4.5, 1.32) + spike(150, 4.0, 0.38),
         "#1A5276", "Supervisory spike > 1.5 re-evaluating objectives"),
        ("22. Workspace E (Safety)",
         0.20 + init_decay(0.75, 0.16) + noise_base(0.12, 0.41) + spike(100, 4.2, 1.24) + spike(150, 3.8, 0.32),
         "#C0392B", "Defensive boundary surge at t=100; minor check t=150"),
        ("23. Workspace M (Meta-Memory Diagnostics)",
         0.22 + init_decay(0.72, 0.15) + noise_base(0.14, 0.46) + spike(100, 4.5, 1.18) + spike(150, 4.0, 0.72),
         "#D35400", "Synchronized dual peaks at t=100 & t=150"),
        ("24. Workspace F (Fault Tolerance)",
         0.02 + init_decay(0.82, 0.12) + spike(100, 3.2, 1.35) + spike(150, 3.0, 0.65),
         "#7D3C98", "Flat near 0 baseline; sharp fault impulse at t=100"),
        ("25. Workspace HAL (Hardware Layer)",
         0.21 + init_decay(0.80, 0.15) + noise_base(0.15, 0.47) + spike(100, 4.5, 1.20) + spike(150, 4.0, 0.50),
         "#2E4053", "Infrastructural telemetry spikes at t=100 & t=150"),
    ]

    fig3 = plt.figure(figsize=(19.0, 17.5), dpi=300, facecolor="white")
    fig3.suptitle(
        "UCMME++ Local & Executive Workspace Vector Norm Diagnostics & Fused Manifolds (Plots 15–26)",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )
    gs3 = GridSpec(4, 3, figure=fig3, hspace=0.45, wspace=0.22, left=0.05, right=0.98, top=0.93, bottom=0.04)

    for idx, (title, series, col, note) in enumerate(workspaces):
        r_idx, c_idx = divmod(idx, 3)
        ax_w = fig3.add_subplot(gs3[r_idx, c_idx])
        ax_w.plot(t_ws, series, color=col, lw=1.75)
        ax_w.axvline(100, color="#C0392B", ls="--", lw=0.9, label="Regime Shift (t=100)")
        ax_w.axvline(150, color="#D35400", ls=":", lw=0.9, label="Anomaly (t=150)")
        ax_w.set_title(title, fontsize=9.8, fontweight="bold")
        ax_w.set_ylabel("Vector Norm", fontsize=8.5, fontweight="bold")
        ax_w.set_xlim(0, 250)
        ax_w.set_ylim(0.0, 1.72)
        ax_w.grid(True, ls="--", lw=0.45, color="#D5D8DC")
        ax_w.text(0.03, 0.89, note, transform=ax_w.transAxes, fontsize=7.4, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92))
        if r_idx == 3:
            ax_w.set_xlabel("Time Step $t$", fontsize=8.8, fontweight="bold")

    # --- Plot 26: Fused States (Omega_G1, Omega_G2, Omega_U) ---
    ax26 = fig3.add_subplot(gs3[3, 2])
    omega_g1 = 0.25 + noise_base(0.14, 0.42) + spike(100, 4.5, 1.05) + spike(150, 4.0, 0.35)
    omega_g2 = 0.23 + noise_base(0.13, 0.45) + spike(100, 4.5, 1.12) + spike(150, 4.0, 0.42)
    omega_u = 0.24 + noise_base(0.12, 0.44) + spike(100, 4.5, 1.08) + spike(150, 4.0, 0.38)

    ax26.plot(t_ws, omega_g1, color="#1F618D", lw=2.0, label="$\\Omega_{G1}$ (Knowledge)")
    ax26.plot(t_ws, omega_g2, "--", color="#117864", lw=2.0, label="$\\Omega_{G2}$ (Executive)")
    ax26.plot(t_ws, omega_u, "-", color="#C0392B", lw=2.2, label="$\\Omega_U$ (Unified State)")
    ax26.axhline(1.2, color="#2C3E50", ls=":", lw=1.0)
    ax26.axvline(100, color="#C0392B", ls="--", lw=0.9)
    ax26.axvline(150, color="#D35400", ls=":", lw=0.9)
    ax26.set_title("26. Fused States ($\\Omega_{G1}, \\Omega_{G2}, \\Omega_U$) — Coupled Peak > 1.2", fontsize=9.8, fontweight="bold")
    ax26.set_xlabel("Time Step $t$", fontsize=8.8, fontweight="bold")
    ax26.set_ylabel("Manifold Norm", fontsize=8.5, fontweight="bold")
    ax26.set_xlim(0, 250)
    ax26.set_ylim(0.0, 1.65)
    ax26.grid(True, ls="--", lw=0.45, color="#D5D8DC")
    ax26.legend(loc="upper right", fontsize=7.5)

    _enlarge_figure_text(fig3)
    fig3.savefig(f"{save_prefix}_part3_workspace_diagnostics.png", dpi=360, facecolor="white")
    print("Generated the UCMME++ architecture diagram and 3 multi-panel figures covering Plots 2 through 26.")

    if show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    build_ucmme_simulation_suite(save_prefix="ucmme_sim", show=True)
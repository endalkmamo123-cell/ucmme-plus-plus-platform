"""
THE UNIFIED COGNITIVE MULTI-MODAL EXECUTIVE (UCMME++) ARCHITECTURE PLATFORM
=============================================================================
PyTorch reference implementation of the UCMME++ forward-pass architecture.
Text, vision, and other modality encoders are expected to provide latent
embeddings through domain_inputs; this file implements the fusion and
executive-processing layers shown in the UCMME++ architecture diagram.

Layers & Blocks Implemented:
  - Layer A: Local Cognitive Layer (Z_{t,j} = {P_{t,j}, M_{t,j}, C_{t,j}, E_{t,j}})
      * Perception Workspace (Omega_{P,t,j} = f_P(X_t))
      * Sensor Workspace (Omega_{S,t,j} = f_S(Sensor_t))
      * Attention Workspace (A_{t,j} = softmax(...))
      * Knowledge Workspace (Omega_{K,t,j} = alpha_K(K + E + G))
      * Reasoning Workspace (Omega_{R,t,j} = alpha_R(R + I + D))
      * Long-Term Memory Workspace (Omega_{L,t,j} = alpha_L(L + Retrieval))
      * Cognitive State Workspace (Omega_{H,t,j} = rho_H H_{t-1,j} + eta_H(C + S))
      * Meta-Memory Workspace (Omega_{MM,t,j} = sigma_M(Meta + Confidence))
  - High-Level Integration & Master Global Workspace:
      * Cross-domain & Master Integration (Omega_{MG,t} = sum_k w_k Omega_{DG,k}, sum w_k = 1)
        covering Language (Omega_{DG,1}), Vision (Omega_{DG,2}),
        Reasoning (Omega_{DG,3}), and Control (Omega_{DG,4})
  - Layer B: Predictive Processing Layer
      * Local Cognitive State Z_{t,j} aggregation & Attention modulation A_{t,j}
  - Layer C: Prediction Error Layer
      * Future Prediction World Model (Z_hat_{t+1,j} = f_W(Z_{t,j}, A_{t,j}, Goal_{t,j}))
      * Prediction Error & Surprise (delta_{t,j} = Z_{t,j} - Z_hat_{t+1,j})
  - Block D: Knowledge Global Workspace (G1)
      * Omega_{G1,t} = (1/N) sum_{j=1}^N g_j A_{t,j} odot (Z_{t,j} + lambda_W Z_hat_{t+1,j})
  - Block E: Executive Global Workspace (G2)
      * Goal Workspace (Omega_{Goal})
      * Executive Workspace (Omega_E)
      * Fault-Tolerance Workspace (Omega_F)
      * Self-Healing Workspace (Omega_{Heal})
      * Communication Workspace (Omega_{Comm})
      * Ethical Workspace (Omega_{Eth})
      * Executive Global Integration (Omega_{G2})
  - Block F: Advanced Cognition, Feedback & Evaluation
      * Uncertainty Workspace (Omega_{UQ} = Var(Z_hat_{t+1}) in (0, 1))
      * Curiosity Workspace (C_t = |delta_t| Omega_{UQ} in (0, 1))
      * Reliability Module (R_t = H_t / (1 + eta |delta_t|) in (0, 1))
      * Self-Healing Drive / Workspace (C_t = |delta_t| Omega_{UQ})
      * Meta-Cognition Workspace (Omega_{Meta} = w_1 |delta_t| + w_2 (1 - R_t) + w_3 GoalGap in (0, 1))
      * Adaptive Gain Controller (gamma_t = softplus(gamma_0 + alpha_R R_t + alpha_Q Omega_{UQ,t} + alpha_delta |delta_t|) >= 0)
  - Unified Cognitive State (Omega_U):
      * Omega_U = beta_1 Omega_{G1} + beta_2 Omega_{G2} + beta_3 delta_t + beta_4 C_t + beta_5 Omega_{Meta} + beta_6 Omega_{UQ}
  - Final UCMME++ Output (U_t):
      * U_t = (R_t * Omega_U * tanh(gamma_t * Omega_U)) / (1 + kappa_t |Omega_U|^p)^r
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. CONFIGURATION & HYPERPARAMETERS
# =============================================================================

@dataclass
class UCMMEConfig:
    """Configuration for dimensions, domains, and bounded parameter ranges."""
    batch_size: int = 2
    num_local_nodes: int = 4          # N local cognitive nodes (j = 1..N)
    latent_dim: int = 64              # Dimension d of workspace representations
    input_dim: int = 128              # Raw sensory/input feature dimension
    sensor_dim: int = 32              # Dedicated telemetry/sensor dimension
    memory_slots: int = 32            # Long-term memory bank size
    domains: List[str] = field(
        default_factory=lambda: ["Language", "Vision", "Reasoning", "Control"]
    )
    # Bounded parameter defaults (see Legends & Notations)
    eta_reliability: float = 1.5      # eta > 0 in R_t = H_t / (1 + eta |delta_t|)
    gamma_0: float = 0.5              # Base gain bias
    compression_p: float = 2.0        # p > 0 in final output denominator
    compression_r: float = 0.5        # r > 0 in final output denominator
    compression_kappa_min: float = 0.5  # Positive floor keeps the output bounded
    dropout: float = 0.1

    def __post_init__(self):
        positive_dimensions = {
            "batch_size": self.batch_size,
            "num_local_nodes": self.num_local_nodes,
            "latent_dim": self.latent_dim,
            "input_dim": self.input_dim,
            "sensor_dim": self.sensor_dim,
            "memory_slots": self.memory_slots,
        }
        invalid_dimensions = [
            name for name, value in positive_dimensions.items()
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ]
        if invalid_dimensions:
            raise ValueError(
                "Configuration dimensions must be positive integers: "
                + ", ".join(invalid_dimensions)
            )
        if (
            not self.domains
            or any(not isinstance(domain, str) or not domain or "." in domain for domain in self.domains)
            or len(set(self.domains)) != len(self.domains)
        ):
            raise ValueError("domains must contain unique, non-empty names without '.'")
        if not math.isfinite(self.eta_reliability) or self.eta_reliability <= 0:
            raise ValueError("eta_reliability must be positive")
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if (
            not math.isfinite(self.compression_p)
            or not math.isfinite(self.compression_r)
            or self.compression_p <= 0
            or self.compression_r <= 0
        ):
            raise ValueError("compression_p and compression_r must be positive")
        if self.compression_p * self.compression_r < 1.0:
            raise ValueError("compression_p * compression_r must be at least 1 for bounded output")
        if not math.isfinite(self.compression_kappa_min) or self.compression_kappa_min <= 0:
            raise ValueError("compression_kappa_min must be positive")


# =============================================================================
# 1. LAYER A: LOCAL COGNITIVE LAYER (Z_{t,j} = {P_{t,j}, M_{t,j}, C_{t,j}, E_{t,j}})
# =============================================================================

class PerceptionWorkspace(nn.Module):
    """Omega_{P,t,j} = f_P(X_t) : Extracts perceptual features for node j."""
    def __init__(self, input_dim: int, latent_dim: int, num_nodes: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim * num_nodes),
            nn.LayerNorm(latent_dim * num_nodes),
            nn.GELU(),
        )

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        # x_t: [B, input_dim] -> [B, N, D]
        B = x_t.shape[0]
        return self.encoder(x_t).view(B, self.num_nodes, -1)


class SensorWorkspace(nn.Module):
    """Omega_{S,t,j} = f_S(Sensor_t) : Encodes low-level sensorimotor telemetry."""
    def __init__(self, sensor_dim: int, latent_dim: int, num_nodes: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.encoder = nn.Sequential(
            nn.Linear(sensor_dim, latent_dim * num_nodes),
            nn.LayerNorm(latent_dim * num_nodes),
            nn.SiLU(),
        )

    def forward(self, sensor_t: torch.Tensor) -> torch.Tensor:
        # sensor_t: [B, sensor_dim] -> [B, N, D]
        B = sensor_t.shape[0]
        return self.encoder(sensor_t).view(B, self.num_nodes, -1)


class AttentionWorkspace(nn.Module):
    """A_{t,j} = softmax(...) : Computes salience attention weights over local workspaces."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(latent_dim, latent_dim)
        self.scale = math.sqrt(latent_dim)

    def forward(
        self,
        omega_p: torch.Tensor,
        omega_s: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # omega_p, omega_s: [B, N, D]
        combined = omega_p + omega_s if context is None else (omega_p + omega_s + context)
        q = self.query(combined)
        k = self.key(combined)
        scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale  # [B, N, N]
        # Collapse across attention keys to yield per-node salience weights A_{t,j} in (0, 1)
        attn_weights = F.softmax(scores.mean(dim=-1, keepdim=True), dim=1)  # [B, N, 1]
        return attn_weights.expand_as(combined)  # [B, N, D]


class KnowledgeWorkspace(nn.Module):
    """Omega_{K,t,j} = alpha_K(K + E + G) : Integrates structured Knowledge, Entities, and Grounding."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.alpha_k = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(
        self,
        k_prior: torch.Tensor,
        e_entities: torch.Tensor,
        g_grounding: torch.Tensor,
    ) -> torch.Tensor:
        return self.alpha_k(k_prior + e_entities + g_grounding)


class ReasoningWorkspace(nn.Module):
    """Omega_{R,t,j} = alpha_R(R + I + D) : Combines Relational, Inductive, and Deductive signals."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.alpha_r = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(
        self,
        r_relational: torch.Tensor,
        i_inductive: torch.Tensor,
        d_deductive: torch.Tensor,
    ) -> torch.Tensor:
        return self.alpha_r(r_relational + i_inductive + d_deductive)


class LongTermMemoryWorkspace(nn.Module):
    """Omega_{L,t,j} = alpha_L(L + Retrieval) : Episodic/semantic memory consolidation & retrieval."""
    def __init__(self, latent_dim: int, memory_slots: int):
        super().__init__()
        self.memory_bank = nn.Parameter(torch.randn(1, memory_slots, latent_dim) * 0.02)
        self.alpha_l = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )

    def forward(self, l_cue: torch.Tensor) -> torch.Tensor:
        # l_cue: [B, N, D]
        B = l_cue.shape[0]
        bank = self.memory_bank.expand(B, -1, -1)  # [B, M, D]
        attn = F.softmax(
            torch.matmul(l_cue, bank.transpose(-1, -2)) / math.sqrt(l_cue.shape[-1]),
            dim=-1,
        )  # [B, N, M]
        retrieval = torch.matmul(attn, bank)  # [B, N, D]
        return self.alpha_l(l_cue + retrieval)


class CognitiveStateWorkspace(nn.Module):
    """Omega_{H,t,j} = rho_H * H_{t-1,j} + eta_H * (C + S) : Recurrent working-memory state."""
    def __init__(self, latent_dim: int):
        super().__init__()
        initial_rho = math.log(0.85 / (1.0 - 0.85))
        self.rho_h = nn.Parameter(torch.full((1, 1, latent_dim), initial_rho))
        self.eta_h = nn.Linear(latent_dim, latent_dim)

    def forward(
        self,
        h_prev: torch.Tensor,
        c_context: torch.Tensor,
        s_state: torch.Tensor,
    ) -> torch.Tensor:
        rho = torch.sigmoid(self.rho_h)  # Stability in (0, 1)
        return rho * h_prev + torch.tanh(self.eta_h(c_context + s_state))


class MetaMemoryWorkspace(nn.Module):
    """Omega_{MM,t,j} = sigma_M(Meta + Confidence) : Tracks memory certainty & provenance."""
    def __init__(self, latent_dim: int):
        super().__init__()
        self.proj = nn.Linear(latent_dim, latent_dim)

    def forward(self, meta_signal: torch.Tensor, confidence_signal: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(meta_signal + confidence_signal))


class LocalCognitiveLayer(nn.Module):
    """
    Layer A: Orchestrates all 8 local cognitive workspaces and produces
    Z_{t,j} = {P_{t,j}, M_{t,j}, C_{t,j}, E_{t,j}} along with Attention A_{t,j}.
    """
    def __init__(self, cfg: UCMMEConfig):
        super().__init__()
        D, N = cfg.latent_dim, cfg.num_local_nodes
        self.perception = PerceptionWorkspace(cfg.input_dim, D, N)
        self.sensor = SensorWorkspace(cfg.sensor_dim, D, N)
        self.attention = AttentionWorkspace(D)
        self.knowledge = KnowledgeWorkspace(D)
        self.reasoning = ReasoningWorkspace(D)
        self.ltm = LongTermMemoryWorkspace(D, cfg.memory_slots)
        self.cognitive_state = CognitiveStateWorkspace(D)
        self.meta_memory = MetaMemoryWorkspace(D)

        # Fusion of {P_{t,j}, M_{t,j}, C_{t,j}, E_{t,j}} into unified node latent Z_{t,j}
        self.z_fusion = nn.Sequential(
            nn.Linear(D * 4, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        sensor_t: torch.Tensor,
        h_prev: torch.Tensor,
        priors: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        omega_p = self.perception(x_t)
        omega_s = self.sensor(sensor_t)
        attn_a = self.attention(omega_p, omega_s, priors.get("attention_bias"))

        omega_k = self.knowledge(
            priors["K"], priors["E"], priors["G"]
        )
        omega_r = self.reasoning(
            priors["R"], priors["I"], priors["D"]
        )
        omega_l = self.ltm(omega_k + omega_r)
        omega_h = self.cognitive_state(h_prev, omega_r, omega_s)
        omega_mm = self.meta_memory(omega_l, omega_h)

        # Group into Z_{t,j} = {P_{t,j}, M_{t,j}, C_{t,j}, E_{t,j}}
        p_part = omega_p + omega_s                    # Perceptual/Sensory component
        m_part = omega_l + omega_mm                   # Memory/Meta-memory component
        c_part = omega_h + omega_r                    # Cognitive/Reasoning component
        e_part = omega_k * attn_a                     # Epistemic/Knowledge-attended component

        z_tj = self.z_fusion(torch.cat([p_part, m_part, c_part, e_part], dim=-1))

        return {
            "Omega_P": omega_p,
            "Omega_S": omega_s,
            "A_tj": attn_a,
            "Omega_K": omega_k,
            "Omega_R": omega_r,
            "Omega_L": omega_l,
            "Omega_H": omega_h,
            "Omega_MM": omega_mm,
            "Z_tj": z_tj,
        }


# =============================================================================
# 2. HIGH-LEVEL INTEGRATION & MASTER GLOBAL WORKSPACE (Omega_{MG,t})
# =============================================================================

class MasterGlobalWorkspace(nn.Module):
    """
    Cross-domain cognition & Master integration:
      Omega_{MG,t} = sum_k w_k * Omega_{DG,k}, where sum_k w_k = 1
      Domains: Omega_{DG,1}=Language, Omega_{DG,2}=Vision,
               Omega_{DG,3}=Reasoning, Omega_{DG,4}=Control
    """
    def __init__(self, latent_dim: int, domains: List[str]):
        super().__init__()
        self.domains = domains
        self.num_domains = len(domains)
        self.domain_projectors = nn.ModuleDict({
            d: nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.GELU(),
            )
            for d in domains
        })
        self.domain_gate = nn.Linear(latent_dim * self.num_domains, self.num_domains)

    def forward(self, domain_inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # Each domain_inputs[d]: [B, D]
        projected = {}
        stacked = []
        for d in self.domains:
            proj_d = self.domain_projectors[d](domain_inputs[d])
            projected[d] = proj_d
            stacked.append(proj_d)

        concat = torch.cat(stacked, dim=-1)                   # [B, K*D]
        weights = F.softmax(self.domain_gate(concat), dim=-1) # [B, K], sum_k w_k = 1

        stack_tensor = torch.stack(stacked, dim=1)            # [B, K, D]
        omega_mg = torch.sum(weights.unsqueeze(-1) * stack_tensor, dim=1)  # [B, D]
        return omega_mg, weights, projected


# =============================================================================
# 3. LAYER B & LAYER C: PREDICTIVE PROCESSING & PREDICTION ERROR LAYER
# =============================================================================

class PredictiveProcessingAndErrorLayer(nn.Module):
    """
    Layer B (Local Cognitive State Z_{t,j} & Attention A_{t,j})
    and Layer C (Prediction Error Layer):
      * Future Prediction World Model: Z_hat_{t+1,j} = f_W(Z_{t,j}, A_{t,j}, Goal_{t,j})
      * Prediction Error & Surprise:   delta_{t,j} = Z_{t,j} - Z_hat_{t+1,j}
    """
    def __init__(self, latent_dim: int):
        super().__init__()
        self.world_model_fw = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(
        self,
        z_tj: torch.Tensor,
        a_tj: torch.Tensor,
        goal_tj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # z_tj, a_tj, goal_tj: [B, N, D]
        wm_in = torch.cat([z_tj, a_tj, goal_tj], dim=-1)
        z_hat_next = self.world_model_fw(wm_in)      # Z_hat_{t+1,j}
        delta_tj = z_tj - z_hat_next                 # delta_{t,j} = Z_{t,j} - Z_hat_{t+1,j}
        return z_hat_next, delta_tj


# =============================================================================
# 4. BLOCK D: KNOWLEDGE GLOBAL WORKSPACE (G1)
# =============================================================================

class KnowledgeGlobalWorkspaceG1(nn.Module):
    """
    Block D: Knowledge Global Workspace (G1) — "What I Know + What I Expect"
      Omega_{G1,t} = (1 / N) * sum_{j=1}^N g_j * A_{t,j} odot (Z_{t,j} + lambda_W * Z_hat_{t+1,j})
    """
    def __init__(self, num_nodes: int, latent_dim: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.g_j = nn.Parameter(torch.ones(1, num_nodes, 1))
        self.lambda_w = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        z_tj: torch.Tensor,
        z_hat_next: torch.Tensor,
        a_tj: torch.Tensor,
    ) -> torch.Tensor:
        # Element-wise Hadamard product (odot) with attention A_{t,j}
        expected_blend = z_tj + self.lambda_w * z_hat_next
        weighted = self.g_j * (a_tj * expected_blend)
        omega_g1 = weighted.mean(dim=1)  # (1/N) sum_{j=1}^N ... -> [B, D]
        return self.norm(omega_g1)


# =============================================================================
# 5. BLOCK E: EXECUTIVE GLOBAL WORKSPACE (G2)
# =============================================================================

class ExecutiveGlobalWorkspaceG2(nn.Module):
    """
    Block E: Executive Global Workspace (G2) — "What I Want + What I Must Maintain"
      Workspaces:
        - Goal Workspace (Omega_{Goal})
        - Executive Workspace (Omega_E)
        - Fault-Tolerance Workspace (Omega_F)
        - Self-Healing Workspace (Omega_{Heal})
        - Communication Workspace (Omega_{Comm})
        - Ethical Workspace (Omega_{Eth})
      Integration equation:
        Omega_{G2} = lambda_g Omega_{Goal} + lambda_F Omega_F + lambda_E Omega_E
                   + lambda_M Omega_M + lambda_H Omega_{Heal} + lambda_C Omega_{Comm}
                   + lambda_{Eth} Omega_{Eth}
    """
    def __init__(self, latent_dim: int):
        super().__init__()
        self.goal_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Tanh())
        self.exec_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU())
        self.fault_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Sigmoid())
        self.heal_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU())
        self.comm_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Tanh())
        self.eth_ws = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Sigmoid())

        # Executive fusion weights W_G (sum w_i = 1 via softmax)
        self.exec_fusion_logits = nn.Parameter(torch.zeros(7))
        self.norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        goal_vec: torch.Tensor,
        omega_mg: torch.Tensor,
        delta_t: torch.Tensor,
        omega_mm: torch.Tensor,
        fault_gate_fg: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        omega_goal = self.goal_ws(goal_vec)
        omega_e = self.exec_ws(omega_mg + goal_vec)
        omega_f = self.fault_ws(delta_t) * fault_gate_fg
        omega_heal = self.heal_ws(omega_f + delta_t)
        omega_comm = self.comm_ws(omega_e)
        omega_eth = self.eth_ws(omega_e + omega_goal)

        lambdas = F.softmax(self.exec_fusion_logits, dim=0)  # sum w_i = 1
        omega_g2 = (
            lambdas[0] * omega_goal
            + lambdas[1] * omega_f
            + lambdas[2] * omega_e
            + lambdas[3] * omega_mm
            + lambdas[4] * omega_heal
            + lambdas[5] * omega_comm
            + lambdas[6] * omega_eth
        )
        subspaces = {
            "Omega_Goal": omega_goal,
            "Omega_E": omega_e,
            "Omega_F": omega_f,
            "Omega_Heal": omega_heal,
            "Omega_Comm": omega_comm,
            "Omega_Eth": omega_eth,
            "lambdas": lambdas,
        }
        return self.norm(omega_g2), subspaces


# =============================================================================
# 6. BLOCK F: ADVANCED COGNITION, FEEDBACK & EVALUATION
# =============================================================================

class AdvancedCognitionBlockF(nn.Module):
    """
    Block F: Advanced Cognition, Feedback & Evaluation
      1. Uncertainty Workspace (Confidence Estimation):
           Omega_{UQ} = Var(Z_hat_{t+1})  -> normalized to [0, 1)
      2. Curiosity Workspace (Exploration Drive):
           C_t = |delta_t| * Omega_{UQ}   -> bounded in [0, 1)
      3. Reliability Module (Trust Estimation):
           R_t = H_t / (1 + eta * |delta_t|) -> bounded in (0, 1)
      4. Meta-Cognition Workspace (Self-Evaluation):
           Omega_{Meta} = w_1 |delta_t| + w_2 (1 - R_t) + w_3 GoalGap -> bounded in (0, 1)
      5. Adaptive Gain Controller:
           gamma_t = softplus(gamma_0 + alpha_R R_t + alpha_Q Omega_{UQ,t} + alpha_delta |delta_t|) >= 0
           where softplus(z) = ln(1 + e^z)
    """
    def __init__(self, latent_dim: int, cfg: UCMMEConfig):
        super().__init__()
        self.eta = cfg.eta_reliability
        self.gamma_0 = cfg.gamma_0

        # Learned trust baseline H_t in (0, 1)
        self.health_estimator = nn.Sequential(
            nn.Linear(latent_dim, 1),
            nn.Sigmoid(),
        )
        # Meta-cognition weights (w_1, w_2, w_3)
        self.meta_weights = nn.Parameter(torch.tensor([0.4, 0.35, 0.25]))

        # Adaptive Gain Controller parameters
        self.alpha_r = nn.Parameter(torch.tensor(0.8))
        self.alpha_q = nn.Parameter(torch.tensor(0.6))
        self.alpha_delta = nn.Parameter(torch.tensor(0.7))

        # Fault-gate activation FG_t
        self.fault_gate_net = nn.Sequential(
            nn.Linear(3, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        z_hat_next: torch.Tensor,
        delta_tj: torch.Tensor,
        omega_h: torch.Tensor,
        goal_vec: torch.Tensor,
        z_t_mean: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # 1. Uncertainty Workspace: Variance across local nodes N, mapped to [0, 1)
        raw_var = torch.var(z_hat_next, dim=1, unbiased=False).mean(dim=-1, keepdim=True)  # [B, 1]
        omega_uq = raw_var / (1.0 + raw_var)  # Bounded variance: [0, 1)

        # Scalar surprise magnitude |delta_t| in (0, 1)
        abs_delta = torch.tanh(delta_tj.abs().mean(dim=(1, 2), keepdim=False).unsqueeze(-1))  # [B, 1]

        # 2. Curiosity Workspace / Self-Healing Drive: C_t = |delta_t| * Omega_{UQ} in [0, 1)
        curiosity_ct = abs_delta * omega_uq

        # 3. Reliability Module: R_t = H_t / (1 + eta * |delta_t|) in (0, 1)
        h_t = self.health_estimator(omega_h.mean(dim=1))  # [B, 1] in (0, 1)
        reliability_rt = h_t / (1.0 + self.eta * abs_delta)

        # 4. Meta-Cognition Workspace: Omega_{Meta} = w_1 |delta_t| + w_2 (1 - R_t) + w_3 GoalGap
        goal_gap = torch.tanh((goal_vec - z_t_mean).abs().mean(dim=-1, keepdim=True))  # [B, 1]
        w = F.softmax(self.meta_weights, dim=0)
        omega_meta = (
            w[0] * abs_delta
            + w[1] * (1.0 - reliability_rt)
            + w[2] * goal_gap
        )  # Range: (0, 1)

        # 5. Adaptive Gain Controller: gamma_t = softplus(gamma_0 + alpha_R R_t + alpha_Q Omega_{UQ} + alpha_delta |delta_t|)
        gain_pre = (
            self.gamma_0
            + self.alpha_r * reliability_rt
            + self.alpha_q * omega_uq
            + self.alpha_delta * abs_delta
        )
        gamma_t = F.softplus(gain_pre)  # ln(1 + e^z) >= 0

        # Fault-Gate Activation FG_t
        fg_t = self.fault_gate_net(torch.cat([abs_delta, omega_uq, 1.0 - reliability_rt], dim=-1))

        return {
            "Omega_UQ": omega_uq,
            "abs_delta": abs_delta,
            "C_t": curiosity_ct,
            "R_t": reliability_rt,
            "Omega_Meta": omega_meta,
            "gamma_t": gamma_t,
            "FG_t": fg_t,
        }


# =============================================================================
# 7. UNIFIED COGNITIVE STATE (Omega_U) & FINAL UCMME++ OUTPUT (U_t)
# =============================================================================

class UnifiedCognitiveStateAndOutput(nn.Module):
    """
    Unified Cognitive State:
      Omega_U = beta_1 Omega_{G1} + beta_2 Omega_{G2} + beta_3 delta_t
              + beta_4 C_t + beta_5 Omega_{Meta} + beta_6 Omega_{UQ}

    Final UCMME++ Output (Bounded Sigmoidal/Hyperbolic Response):
      U_t = (R_t * Omega_U * tanh(gamma_t * Omega_U)) / (1 + kappa_t * |Omega_U|^p)^r
    """
    def __init__(self, latent_dim: int, cfg: UCMMEConfig):
        super().__init__()
        self.p = cfg.compression_p
        self.r = cfg.compression_r
        self.kappa_min = cfg.compression_kappa_min

        # Beta weighting coefficients (beta_R > 0 enforced via softplus)
        self.beta_raw = nn.Parameter(torch.ones(6))

        # Dynamic compression parameter kappa_t > 0
        self.kappa_net = nn.Sequential(
            nn.Linear(latent_dim, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        omega_g1: torch.Tensor,
        omega_g2: torch.Tensor,
        delta_t_vec: torch.Tensor,
        feedback: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        betas = F.softplus(self.beta_raw)  # Strictly positive (> 0)

        # Expand scalar terms C_t, Omega_Meta, Omega_UQ across latent dimensions
        c_vec = feedback["C_t"].expand_as(omega_g1)
        meta_vec = feedback["Omega_Meta"].expand_as(omega_g1)
        uq_vec = feedback["Omega_UQ"].expand_as(omega_g1)

        omega_u = (
            betas[0] * omega_g1
            + betas[1] * omega_g2
            + betas[2] * delta_t_vec
            + betas[3] * c_vec
            + betas[4] * meta_vec
            + betas[5] * uq_vec
        )

        # Positive kappa and p*r >= 1 keep each output component bounded.
        r_t = feedback["R_t"]          # [B, 1] in (0, 1)
        gamma_t = feedback["gamma_t"]  # [B, 1] >= 0
        kappa_t = self.kappa_net(omega_u) + self.kappa_min

        numerator = r_t * omega_u * torch.tanh(gamma_t * omega_u)
        denominator = torch.pow(1.0 + kappa_t * torch.pow(omega_u.abs() + 1e-8, self.p), self.r)
        u_t = numerator / denominator

        return omega_u, u_t


# =============================================================================
# 8. COMPLETE UCMME++ ARCHITECTURE PLATFORM
# =============================================================================

class UCMMEPlusPlusPlatform(nn.Module):
    """End-to-end Unified Cognitive Multi-Modal Executive (UCMME++) Platform."""
    def __init__(self, cfg: Optional[UCMMEConfig] = None):
        super().__init__()
        self.cfg = cfg or UCMMEConfig()
        D, N = self.cfg.latent_dim, self.cfg.num_local_nodes

        self.layer_a = LocalCognitiveLayer(self.cfg)
        self.master_gw = MasterGlobalWorkspace(D, self.cfg.domains)
        self.layer_bc = PredictiveProcessingAndErrorLayer(D)
        self.block_d_g1 = KnowledgeGlobalWorkspaceG1(N, D)
        self.block_e_g2 = ExecutiveGlobalWorkspaceG2(D)
        self.block_f_adv = AdvancedCognitionBlockF(D, self.cfg)
        self.output_head = UnifiedCognitiveStateAndOutput(D, self.cfg)

    def forward(
        self,
        x_t: torch.Tensor,
        sensor_t: torch.Tensor,
        goal_t: torch.Tensor,
        domain_inputs: Optional[Dict[str, torch.Tensor]] = None,
        h_prev: Optional[torch.Tensor] = None,
        priors: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run one time step; pass returned Omega_H_next as h_prev on the next step.

        Missing built-in domain embeddings are summarized from local workspaces.
        Any custom configured domain must be supplied in domain_inputs.
        """
        if x_t.ndim != 2 or x_t.shape[1] != self.cfg.input_dim:
            raise ValueError(f"x_t must have shape (batch, {self.cfg.input_dim})")
        B = x_t.shape[0]
        if B == 0:
            raise ValueError("x_t must contain at least one batch item")
        N, D = self.cfg.num_local_nodes, self.cfg.latent_dim
        device = x_t.device

        if sensor_t.shape != (B, self.cfg.sensor_dim):
            raise ValueError(f"sensor_t must have shape ({B}, {self.cfg.sensor_dim})")
        if goal_t.shape != (B, D):
            raise ValueError(f"goal_t must have shape ({B}, {D})")
        if h_prev is None:
            h_prev = torch.zeros(B, N, D, device=device, dtype=x_t.dtype)
        elif h_prev.shape != (B, N, D):
            raise ValueError(f"h_prev must have shape ({B}, {N}, {D})")

        if priors is None:
            priors = {
                k: torch.zeros(B, N, D, device=device, dtype=x_t.dtype)
                for k in ["K", "E", "G", "R", "I", "D"]
            }
        else:
            required_priors = {"K", "E", "G", "R", "I", "D"}
            missing_priors = required_priors - set(priors)
            if missing_priors:
                raise ValueError(
                    "priors is missing required entries: "
                    + ", ".join(sorted(missing_priors))
                )
            for name in required_priors | ({"attention_bias"} & set(priors)):
                if priors[name].shape != (B, N, D):
                    raise ValueError(f"priors[{name!r}] must have shape ({B}, {N}, {D})")

        # 1. Layer A: Local Cognitive Layer
        local_out = self.layer_a(x_t, sensor_t, h_prev, priors)
        z_tj = local_out["Z_tj"]      # [B, N, D]
        a_tj = local_out["A_tj"]      # [B, N, D]

        # 2. High-Level Master Global Workspace Integration (Omega_{MG,t})
        # Feed local summary into Reasoning/Control if not externally supplied
        enriched_domains = dict(domain_inputs or {})
        unknown_domains = set(enriched_domains) - set(self.cfg.domains)
        if unknown_domains:
            raise ValueError(
                "domain_inputs contains domains not configured in UCMMEConfig: "
                + ", ".join(sorted(unknown_domains))
            )
        local_domain_defaults = {
            "Language": z_tj.mean(dim=1),
            "Vision": local_out["Omega_P"].mean(dim=1),
            "Reasoning": local_out["Omega_R"].mean(dim=1),
            "Control": local_out["Omega_H"].mean(dim=1),
        }
        missing_domains = [
            domain for domain in self.cfg.domains
            if domain not in enriched_domains and domain not in local_domain_defaults
        ]
        if missing_domains:
            raise ValueError(
                "domain_inputs must provide embeddings for configured domains: "
                + ", ".join(missing_domains)
            )
        for domain in self.cfg.domains:
            if domain not in enriched_domains:
                enriched_domains[domain] = local_domain_defaults[domain]
            if enriched_domains[domain].shape != (B, D):
                raise ValueError(
                    f"domain_inputs[{domain!r}] must have shape ({B}, {D})"
                )
        omega_mg, domain_weights, _ = self.master_gw(enriched_domains)

        # 3. Layer B & C: Predictive Processing & Prediction Error Layer
        goal_tj = goal_t.unsqueeze(1).expand(-1, N, -1)  # [B, N, D]
        z_hat_next, delta_tj = self.layer_bc(z_tj, a_tj, goal_tj)
        delta_t_mean = delta_tj.mean(dim=1)              # [B, D]

        # 4. Block D: Knowledge Global Workspace (G1)
        omega_g1 = self.block_d_g1(z_tj, z_hat_next, a_tj)

        # 5. Block F: Advanced Cognition, Feedback & Evaluation
        feedback = self.block_f_adv(
            z_hat_next=z_hat_next,
            delta_tj=delta_tj,
            omega_h=local_out["Omega_H"],
            goal_vec=goal_t,
            z_t_mean=z_tj.mean(dim=1),
        )

        # 6. Block E: Executive Global Workspace (G2)
        omega_g2, exec_subspaces = self.block_e_g2(
            goal_vec=goal_t,
            omega_mg=omega_mg,
            delta_t=delta_t_mean,
            omega_mm=local_out["Omega_MM"].mean(dim=1),
            fault_gate_fg=feedback["FG_t"],
        )

        # 7. Unified Cognitive State (Omega_U) & Final Bounded Output (U_t)
        omega_u, u_t = self.output_head(
            omega_g1=omega_g1,
            omega_g2=omega_g2,
            delta_t_vec=delta_t_mean,
            feedback=feedback,
        )

        return {
            "U_t": u_t,
            "Omega_U": omega_u,
            "Omega_G1": omega_g1,
            "Omega_G2": omega_g2,
            "Omega_MG": omega_mg,
            "domain_weights": domain_weights,
            "Z_tj": z_tj,
            "Z_hat_next": z_hat_next,
            "delta_tj": delta_tj,
            "Omega_H_next": local_out["Omega_H"],
            **feedback,
            **exec_subspaces,
        }


# =============================================================================
# 9. DEMONSTRATION & VERIFICATION RUNNER
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(42)
    config = UCMMEConfig(batch_size=4, num_local_nodes=4, latent_dim=64)
    model = UCMMEPlusPlusPlatform(config)

    B = config.batch_size
    x_t = torch.randn(B, config.input_dim)
    sensor_t = torch.randn(B, config.sensor_dim)
    goal_t = torch.randn(B, config.latent_dim)
    domain_inputs = {
        d: torch.randn(B, config.latent_dim) for d in config.domains
    }

    outputs = model(x_t, sensor_t, goal_t, domain_inputs)

    print("=== UCMME++ ARCHITECTURE PLATFORM FORWARD PASS ===")
    print(f"Final Output U_t shape        : {tuple(outputs['U_t'].shape)}")
    print(f"Unified Cognitive Omega_U     : {tuple(outputs['Omega_U'].shape)}")
    print(f"Knowledge GW (Omega_G1)       : {tuple(outputs['Omega_G1'].shape)}")
    print(f"Executive GW (Omega_G2)       : {tuple(outputs['Omega_G2'].shape)}")
    print(f"Master GW (Omega_MG)          : {tuple(outputs['Omega_MG'].shape)}")
    print(f"Uncertainty Omega_UQ (0,1)    : {outputs['Omega_UQ'].squeeze(-1).tolist()}")
    print(f"Curiosity C_t (0,1)           : {outputs['C_t'].squeeze(-1).tolist()}")
    print(f"Reliability R_t (0,1)         : {outputs['R_t'].squeeze(-1).tolist()}")
    print(f"Meta-Cognition Omega_Meta(0,1): {outputs['Omega_Meta'].squeeze(-1).tolist()}")
    print(f"Adaptive Gain gamma_t (>=0)   : {outputs['gamma_t'].squeeze(-1).tolist()}")
    print(f"Final U_t norm                : {outputs['U_t'].norm(dim=-1).tolist()}")

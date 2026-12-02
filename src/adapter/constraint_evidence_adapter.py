"""
Constraint Evidence Adapter (CE-Adapter).
Injects evidence into gmap hidden states before the classification head.
h'_t = h_t + g_t * delta(h_t, evidence)
"""
import torch
import torch.nn as nn


class ConstraintEvidenceAdapter(nn.Module):
    """
    Gated evidence-constrained adapter.
    Takes per-node hidden states and global evidence vector,
    produces adapted hidden states.

    h'_t = h_t + gate(evidence) * delta(h_t, evidence)
    """

    def __init__(self, hidden_size=768, evidence_dim=10, bottleneck=128):
        super().__init__()
        input_dim = hidden_size + evidence_dim

        self.delta = nn.Sequential(
            nn.Linear(input_dim, bottleneck),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(bottleneck, hidden_size),
        )

        self.gate = nn.Sequential(
            nn.Linear(input_dim, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, 1),
            nn.Sigmoid(),
        )

        self._enabled = True

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def forward(self, gmap_embeds, evidence):
        """
        Args:
            gmap_embeds: [batch, num_nodes, hidden_size] or [num_nodes, hidden_size]
            evidence:   [batch, evidence_dim] or [evidence_dim]

        Returns:
            adapted_embeds: same shape as gmap_embeds
            gate_values: [batch, num_nodes] or [num_nodes] — interpretable gate
        """
        if not self._enabled or evidence is None:
            return gmap_embeds, torch.zeros(1)

        # Normalize shapes: both should have batch dimension
        if gmap_embeds.dim() == 2:
            gmap_embeds = gmap_embeds.unsqueeze(0)  # [N, H] → [1, N, H]
        if evidence.dim() == 1:
            evidence = evidence.unsqueeze(0)  # [E] → [1, E]

        batch_size, num_nodes, hidden_size = gmap_embeds.shape
        if evidence.size(0) == 1 and batch_size > 1:
            evidence = evidence.expand(batch_size, -1)
        elif evidence.size(0) != batch_size:
            raise ValueError(
                f"Evidence batch ({evidence.size(0)}) must match gmap batch ({batch_size})"
            )

        # Broadcast evidence to each node
        evidence_expanded = evidence.unsqueeze(1).expand(-1, num_nodes, -1)

        # Concatenate
        z = torch.cat([gmap_embeds, evidence_expanded], dim=-1)  # [B, N, H+E]

        # Delta and gate
        delta_h = self.delta(z)        # [B, N, H]
        g = self.gate(z)                # [B, N, 1]

        # Apply
        adapted = gmap_embeds + g * delta_h

        return adapted, g.squeeze(-1)


def build_evidence_vector(eam_scores, vlm_scores):
    """
    Build evidence vector from EAM and VLM scores.
    Uses a fixed set of evidence dimensions for compatibility.

    Args:
        eam_scores: dict of EAM typed scores
        vlm_scores: dict of VLM features

    Returns:
        torch.Tensor of shape [evidence_dim]
    """
    keys = [
        # EAM features
        "action_entropy", "coverage_score", "repetition_score",
        "ambiguity_score", "conflict_score", "infeasibility_score",
        "progress_score", "stop_confidence",
        "final_goal_evidence_score", "aux_unmatched_score",
        # VLM features
        "vlm_ambiguity_score", "vlm_conflict_score",
        "vlm_final_goal_evidence_score", "vlm_aux_evidence_score",
        "vlm_aux_goal_gap",
    ]

    combined = {}
    if eam_scores:
        combined.update(eam_scores)
    if vlm_scores:
        combined.update(vlm_scores)

    vec = [combined.get(k, 0.0) for k in keys]
    return torch.tensor(vec, dtype=torch.float32)

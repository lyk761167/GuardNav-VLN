"""Lightweight VLM evidence extractor (Path B, MVP).

Computes 5 cosine-similarity-based scalars per active env per step from:
    - pano CLIP image embeddings already produced by the ETPNav backbone
      (`obs['pano_rgb']` / `wp_outputs['pano_rgb']`, shape [B, 12, 512])
    - cached CLIP text embeddings of the raw instruction (one [512] vector
      per episode; encoded once at the start of each rollout).

These scalars fill the 5 VLM slots of the existing 15-D evidence vector
(see ``constraint_evidence_adapter.build_evidence_vector``):
    vlm_final_goal_evidence_score, vlm_aux_goal_gap, vlm_ambiguity_score,
    vlm_aux_evidence_score, vlm_conflict_score.
The EAM slot ``final_goal_evidence_score`` reuses ``vlm_final_goal_evidence_score``.

All ops run under ``torch.no_grad()`` so this module never contributes
gradient. The CLIP model is the same frozen ViT-B/32 used as the visual
backbone (CLIPEncoder); we only call ``encode_text`` on the language side,
adding effectively zero GPU/parameter overhead.
"""
import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


class ClipEvidenceExtractor:
    AMBIGUITY_TEMP = 0.07  # softmax temperature; CLIP logit_scale ~14, so 1/14≈0.07
    NUM_VIEWS = 12
    EVIDENCE_KEYS = (
        "vlm_final_goal_evidence_score",
        "vlm_aux_goal_gap",
        "vlm_ambiguity_score",
        "vlm_aux_evidence_score",
        "vlm_conflict_score",
    )

    def __init__(self, clip_model, device, cache_size: int = 8192):
        self.clip = clip_model
        self.device = device
        self._text_cache: Dict[str, torch.Tensor] = {}
        self._cache_size = cache_size
        # logged once per process
        self._logged_dim_check = False

    @staticmethod
    def _safe_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode raw instruction strings -> [N, D] L2-normalized CLIP text emb.

        Cached by exact string. Truncates to 77 tokens (CLIP context length).
        """
        import clip  # OpenAI CLIP, available in vlnce env

        N = len(texts)
        out: List[Optional[torch.Tensor]] = [None] * N
        miss_idx: List[int] = []
        miss_text: List[str] = []
        for i, t in enumerate(texts):
            cached = self._text_cache.get(t)
            if cached is not None:
                out[i] = cached
            else:
                miss_idx.append(i)
                miss_text.append(t)

        if miss_text:
            try:
                tokens = clip.tokenize(miss_text, truncate=True).to(self.device)
            except Exception:
                # fallback: trim to first ~50 words
                trimmed = [" ".join(t.split()[:50]) for t in miss_text]
                tokens = clip.tokenize(trimmed, truncate=True).to(self.device)
            feats = self.clip.encode_text(tokens).float()
            feats = self._safe_norm(feats)
            for j, idx in enumerate(miss_idx):
                emb = feats[j].detach()
                out[idx] = emb
                if len(self._text_cache) < self._cache_size:
                    self._text_cache[texts[idx]] = emb

        return torch.stack(out, dim=0)  # [N, D]

    @torch.no_grad()
    def compute_evidence(
        self,
        pano_emb: torch.Tensor,
        text_emb: torch.Tensor,
        heading_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Compute 5 VLM evidence scalars.

        Args:
            pano_emb: [B, 12, D] CLIP image embeddings (un-normalized OK).
            text_emb: [B, D] L2-normalized CLIP text embeddings.
            heading_idx: which of the 12 views corresponds to current heading
                (R2R-CE habitat: view 0 = forward).

        Returns:
            dict of 5 keys, each [B] cpu float32 tensor in [0, 1].
        """
        if pano_emb is None or text_emb is None:
            return {}
        if pano_emb.dim() != 3 or pano_emb.size(1) != self.NUM_VIEWS:
            return {}
        if not self._logged_dim_check:
            assert pano_emb.size(-1) == text_emb.size(-1), (
                f"pano dim {pano_emb.size(-1)} != text dim {text_emb.size(-1)}; "
                "CLIP image/text emb mismatch (is rgb_encoder really CLIP ViT-B/32?)"
            )
            self._logged_dim_check = True

        pano = self._safe_norm(pano_emb.float())              # [B, 12, D]
        text = text_emb.float()                                # [B, D] (already normalized)
        cos = torch.einsum("bvd,bd->bv", pano, text).clamp(-1.0, 1.0)  # [B, 12]

        max_cos = cos.amax(dim=1)                              # [B]
        mean_cos = cos.mean(dim=1)                             # [B]
        k_top = min(3, cos.size(1))
        top_mean = cos.topk(k=k_top, dim=1).values.mean(dim=1) # [B]

        probs = F.softmax(cos / self.AMBIGUITY_TEMP, dim=1)
        log_probs = probs.clamp_min(1e-9).log()
        entropy = -(probs * log_probs).sum(dim=1)              # [B]
        max_entropy = math.log(self.NUM_VIEWS)
        ent_norm = entropy / max_entropy                       # [B] in [0, 1]

        heading_cos = cos[:, heading_idx]                      # [B]

        out = {
            "vlm_final_goal_evidence_score": max_cos.clamp(0.0, 1.0).cpu(),
            "vlm_aux_goal_gap": (max_cos - mean_cos).clamp(0.0, 1.0).cpu(),
            "vlm_ambiguity_score": ent_norm.clamp(0.0, 1.0).cpu(),
            "vlm_aux_evidence_score": top_mean.clamp(0.0, 1.0).cpu(),
            "vlm_conflict_score": (max_cos - heading_cos).clamp(0.0, 1.0).cpu(),
        }
        return out


def get_clip_model_from_policy(policy):
    """Walk through DDP / DataParallel wrappers to grab the CLIP ViT-B/32 model
    that lives inside ``CLIPEncoder``.

    Returns the underlying ``clip.model.CLIP`` object (frozen, eval mode), or
    None if the policy doesn't carry a CLIP-based rgb_encoder.
    """
    net = getattr(policy, "net", policy)
    inner = getattr(net, "module", net)
    rgb_encoder = getattr(inner, "rgb_encoder", None)
    if rgb_encoder is None:
        return None
    return getattr(rgb_encoder, "model", None)

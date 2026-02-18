from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelShape:
    vocab_size: int
    embed_dim: int
    hidden_dim: int


class LateInteractionRetriever(nn.Module):
    """ColBERT-style late-interaction retriever with optional query-adaptive token gating."""

    def __init__(self, shape: ModelShape):
        super().__init__()
        self.embedding = nn.Embedding(shape.vocab_size, shape.embed_dim, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(shape.embed_dim, shape.hidden_dim),
            nn.GELU(),
            nn.Linear(shape.hidden_dim, shape.embed_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(shape.embed_dim * 2, shape.hidden_dim),
            nn.GELU(),
            nn.Linear(shape.hidden_dim, 1),
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raw = self.embedding(input_ids)
        encoded = self.encoder(raw)
        encoded = torch.nn.functional.normalize(encoded, p=2, dim=-1)
        encoded = encoded * attention_mask.unsqueeze(-1)
        return encoded

    def _adaptive_gate(
        self,
        query_emb: torch.Tensor,
        query_mask: torch.Tensor,
        passage_emb: torch.Tensor,
        passage_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_mask_f = query_mask.float().unsqueeze(-1)
        query_summary = (query_emb * query_mask_f).sum(dim=1) / query_mask_f.sum(dim=1).clamp_min(1.0)
        expanded_query = query_summary.unsqueeze(1).expand_as(passage_emb)
        gate_input = torch.cat([passage_emb, expanded_query], dim=-1)
        logits = self.gate_head(gate_input).squeeze(-1)
        probs = torch.sigmoid(logits)
        return probs * passage_mask.float()

    def _fixed_topk_gate(self, passage_mask: torch.Tensor, fixed_topk: int) -> torch.Tensor:
        batch, plen = passage_mask.shape
        ranks = torch.arange(plen, device=passage_mask.device).unsqueeze(0).expand(batch, -1)
        gate = (ranks < fixed_topk) & passage_mask
        return gate.float()

    @staticmethod
    def maxsim_score(
        query_emb: torch.Tensor,
        query_mask: torch.Tensor,
        passage_emb: torch.Tensor,
        passage_mask: torch.Tensor,
    ) -> torch.Tensor:
        sim = torch.einsum("bqd,bpd->bqp", query_emb, passage_emb)
        sim = sim.masked_fill(~passage_mask.unsqueeze(1), -1e4)
        max_sim = sim.max(dim=-1).values
        max_sim = max_sim * query_mask.float()
        return max_sim.sum(dim=-1) / query_mask.float().sum(dim=-1).clamp_min(1.0)

    def score(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        passage_ids: torch.Tensor,
        passage_mask: torch.Tensor,
        pruning_mode: str,
        fixed_topk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_emb = self.encode(query_ids, query_mask)
        passage_emb = self.encode(passage_ids, passage_mask)

        if pruning_mode == "adaptive":
            gate = self._adaptive_gate(query_emb, query_mask, passage_emb, passage_mask)
        elif pruning_mode == "fixed_topk":
            gate = self._fixed_topk_gate(passage_mask, fixed_topk=fixed_topk)
        elif pruning_mode == "none":
            gate = passage_mask.float()
        else:
            raise ValueError(f"Unsupported pruning mode: {pruning_mode}")

        pruned_passage_emb = passage_emb * gate.unsqueeze(-1)
        keep_rate = gate.sum(dim=-1) / passage_mask.float().sum(dim=-1).clamp_min(1.0)
        score = self.maxsim_score(query_emb, query_mask, pruned_passage_emb, passage_mask)
        return score, keep_rate

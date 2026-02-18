from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import torch

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class BatchEncoding:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class SimpleTokenizer:
    PAD = "[PAD]"
    UNK = "[UNK]"

    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}
        self.pad_id = token_to_id[self.PAD]
        self.unk_id = token_to_id[self.UNK]

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        max_vocab_size: int = 50_000,
        min_freq: int = 1,
    ) -> "SimpleTokenizer":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(cls._tokenize_text(text))

        most_common = [token for token, freq in counts.most_common() if freq >= min_freq]
        tokens = [cls.PAD, cls.UNK] + most_common[: max_vocab_size - 2]
        token_to_id = {token: idx for idx, token in enumerate(tokens)}
        return cls(token_to_id=token_to_id)

    @staticmethod
    def _tokenize_text(text: str) -> list[str]:
        if not isinstance(text, str):
            text = str(text)
        return [token.lower() for token in TOKEN_PATTERN.findall(text)]

    def encode(self, text: str, max_length: int) -> tuple[list[int], list[int]]:
        tokens = self._tokenize_text(text)
        token_ids = [self.token_to_id.get(token, self.unk_id) for token in tokens[:max_length]]

        attention = [1] * len(token_ids)
        if len(token_ids) < max_length:
            pad_len = max_length - len(token_ids)
            token_ids.extend([self.pad_id] * pad_len)
            attention.extend([0] * pad_len)

        return token_ids, attention

    def batch_encode(self, texts: list[str], max_length: int, device: torch.device) -> BatchEncoding:
        all_ids: list[list[int]] = []
        all_masks: list[list[int]] = []
        for text in texts:
            token_ids, attention = self.encode(text, max_length=max_length)
            all_ids.append(token_ids)
            all_masks.append(attention)

        return BatchEncoding(
            input_ids=torch.tensor(all_ids, dtype=torch.long, device=device),
            attention_mask=torch.tensor(all_masks, dtype=torch.bool, device=device),
        )

    def to_state(self) -> dict[str, object]:
        return {
            "token_to_id": self.token_to_id,
        }

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "SimpleTokenizer":
        token_to_id = {str(token): int(idx) for token, idx in dict(state["token_to_id"]).items()}
        return cls(token_to_id=token_to_id)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

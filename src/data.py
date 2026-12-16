"""Datasets for Phase 0 (SpamLang) and Phase 2/3 (Memmap Pretraining Shards)."""
from __future__ import annotations

import glob
import os
from typing import Iterator, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset


class SpamLangBatchGenerator:
    """Faithful implementation of SpamLang from Godey & Artzi (arXiv:2603.10145, Sec. 3.2).

    Each sequence consists of a single uniformly sampled symbol w in [0, V) repeated
    across the full sequence length: (w, w, ..., w).
    Target at every position is w (next-token prediction = identity copying).

    Even though D >= 2 is theoretically 100% expressive (Prop. 2.4), standard rank-D LM heads
    fail to learn this trivial language once V >= 32k..131k due to the gradient bottleneck.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int = 128,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.device = torch.device(device)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        symbols = torch.randint(
            0, self.vocab_size, (batch_size, 1), generator=self.gen, dtype=torch.long
        )
        seq = symbols.expand(batch_size, self.seq_len + 1).contiguous()
        x = seq[:, :-1].contiguous().to(self.device)
        y = seq[:, 1:].contiguous().to(self.device)
        return x, y


class MemmapTokenDataset(Dataset):
    """Fast memory-mapped token shard dataset (.bin files of uint16 or uint32 token IDs).

    Compatible with FineWeb-Edu / ClimbMix / Megatron / nanoGPT pre-tokenized shards.
    """

    def __init__(
        self,
        data_pattern: str,
        seq_len: int = 1024,
        dtype: str = "uint32",
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        files = sorted(glob.glob(data_pattern))
        if not files:
            raise FileNotFoundError(f"No token shards matched pattern: {data_pattern}")
        self.shards: List[np.memmap] = [np.memmap(f, dtype=self.np_dtype, mode="r") for f in files]
        self.shard_windows = [max(0, (len(s) - 1) // seq_len) for s in self.shards]
        self.cum_windows = np.cumsum([0] + self.shard_windows)
        self.total_windows = int(self.cum_windows[-1])
        if self.total_windows == 0:
            raise ValueError(f"Shards in {data_pattern} have fewer than seq_len+1 tokens")

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        shard_idx = int(np.searchsorted(self.cum_windows, idx, side="right") - 1)
        local_idx = idx - int(self.cum_windows[shard_idx])
        start = local_idx * self.seq_len
        arr = self.shards[shard_idx][start : start + self.seq_len + 1].astype(np.int64)
        t = torch.from_numpy(arr)
        return t[:-1], t[1:]


class SyntheticZipfBatchGenerator:
    """Zero-dependency Zipfian bigram/trigram stream for rapid pipeline & diagnostics smoke tests."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int = 128,
        seed: int = 123,
        device: torch.device | str = "cpu",
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.device = torch.device(device)
        rng = np.random.default_rng(seed)
        ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
        probs = 1.0 / (ranks ** 1.05)
        probs /= probs.sum()
        self.cdf = np.cumsum(probs)
        self.rng = rng

    def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.rng.random((batch_size, self.seq_len + 1))
        ids = np.searchsorted(self.cdf, u).clip(0, self.vocab_size - 1).astype(np.int64)
        t = torch.from_numpy(ids)
        return (
            t[:, :-1].contiguous().to(self.device),
            t[:, 1:].contiguous().to(self.device),
        )

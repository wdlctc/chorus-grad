"""Codebook and balanced semantic cluster builders for PWR-Head (5B) and Wide-HSM (5A)."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def build_product_codebooks(
    vocab_size: int,
    num_codebooks: int = 4,
    codebook_size: int = 1024,
    mode: str = "orthogonal_hash",
    embeddings: torch.Tensor | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Build [K, V] integer codebook assignment table mapping each token id -> [0, M).

    Modes:
      - 'orthogonal_hash': Balanced deterministic multi-hash product codes. Every codebook
        is nearly perfectly balanced (each bucket gets floor/ceil(V/M) tokens) and mutually
        independent across k=0..K-1, maximizing effective rank K*M.
      - 'radix_plus_hash': Codebook 0 = coarse block/frequency partition (v // block),
        Codebook 1 = fine stride (v % M), Codebooks 2..K-1 = balanced random permutations.
      - 'semantic_plus_hash': Codebook 0 = balanced K-Means semantic clusters on `embeddings`
        (falls back to radix if embeddings is None), Codebooks 1..K-1 = balanced permutations.
    """
    g = torch.Generator().manual_seed(seed)
    codes = torch.empty((num_codebooks, vocab_size), dtype=torch.long)

    def _balanced_perm_bucket(gen: torch.Generator) -> torch.Tensor:
        perm = torch.randperm(vocab_size, generator=gen)
        # Assign evenly to [0, M)
        buckets = torch.arange(vocab_size, dtype=torch.long) % codebook_size
        out = torch.empty(vocab_size, dtype=torch.long)
        out[perm] = buckets
        return out

    start_k = 0
    if mode == "semantic_plus_hash" and embeddings is not None:
        c0, _ = build_balanced_clusters(
            embeddings, num_clusters=codebook_size, num_iters=15, seed=seed
        )
        codes[0] = c0
        start_k = 1
    elif mode in ("radix_plus_hash", "semantic_plus_hash"):
        # Coarse frequency/id partition (for BPE tokenizers, lower IDs = higher frequency)
        block = max(1, math.ceil(vocab_size / codebook_size))
        codes[0] = (torch.arange(vocab_size, dtype=torch.long) // block).clamp(
            max=codebook_size - 1
        )
        start_k = 1
        if num_codebooks >= 2 and mode == "radix_plus_hash":
            codes[1] = torch.arange(vocab_size, dtype=torch.long) % codebook_size
            start_k = 2

    for k in range(start_k, num_codebooks):
        codes[k] = _balanced_perm_bucket(g)

    return codes


@torch.no_grad()
def build_balanced_clusters(
    embeddings: torch.Tensor | None,
    vocab_size: int | None = None,
    num_clusters: int = 512,
    num_iters: int = 15,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition vocab [0..V-1] into `num_clusters` balanced clusters of size <= R = ceil(V / C).

    Returns:
        cluster_ids: [V] long tensor in [0, C)
        intra_ids:   [V] long tensor in [0, R)

    If `embeddings` is provided ([V, D]), runs fast cosine K-Means followed by greedy
    capacity-constrained balanced assignment so every cluster has at most R tokens.
    If `embeddings` is None (e.g. SpamLang or cold start), performs balanced contiguous
    or random-balanced partitioning.
    """
    if embeddings is None:
        assert vocab_size is not None, "Must provide vocab_size when embeddings is None"
        V = vocab_size
        C = min(num_clusters, V)
        R = math.ceil(V / C)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(V, generator=g)
        cluster_ids = torch.empty(V, dtype=torch.long)
        intra_ids = torch.empty(V, dtype=torch.long)
        flat_idx = torch.arange(V, dtype=torch.long)
        cluster_ids[perm] = flat_idx // R
        intra_ids[perm] = flat_idx % R
        return cluster_ids, intra_ids

    device = embeddings.device
    V, D = embeddings.shape
    C = min(num_clusters, V)
    R = math.ceil(V / C)
    x = F.normalize(embeddings.float(), dim=-1)

    g = torch.Generator(device="cpu").manual_seed(seed)
    init_idx = torch.randperm(V, generator=g)[:C].to(device)
    centroids = x[init_idx].clone()  # [C, D]

    # Mini-batch / chunked cosine K-Means for speed and low memory on V=152k
    chunk = 8192
    assignments = torch.zeros(V, dtype=torch.long, device=device)
    for _ in range(num_iters):
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            sims = x[s:e] @ centroids.T  # [chunk, C]
            assignments[s:e] = sims.argmax(dim=-1)
        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(C, dtype=torch.float32, device=device)
        new_centroids.index_add_(0, assignments, x)
        counts.index_add_(0, assignments, torch.ones(V, dtype=torch.float32, device=device))
        non_empty = counts > 0
        new_centroids[non_empty] = F.normalize(new_centroids[non_empty], dim=-1)
        # Re-seed empty clusters if any
        if not non_empty.all():
            n_empty = int((~non_empty).sum().item())
            reseed = torch.randperm(V, generator=g)[:n_empty].to(device)
            new_centroids[~non_empty] = x[reseed]
        centroids = new_centroids

    # Balanced assignment on CPU (fast O(V) greedy overflow redistribution)
    x_cpu = x.cpu()
    c_cpu = centroids.cpu()
    # Compute top-4 candidate clusters per token in chunks
    top_k = min(8, C)
    top_vals = torch.empty((V, top_k), dtype=torch.float32)
    top_idx = torch.empty((V, top_k), dtype=torch.long)
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        sims = x_cpu[s:e] @ c_cpu.T
        vals, idx = sims.topk(top_k, dim=-1)
        top_vals[s:e] = vals
        top_idx[s:e] = idx

    # Sort tokens by confidence (highest top-1 similarity first)
    order = top_vals[:, 0].argsort(descending=True).tolist()
    counts_list = [0] * C
    cluster_ids = torch.full((V,), -1, dtype=torch.long)
    intra_ids = torch.zeros(V, dtype=torch.long)

    overflow = []
    for tok in order:
        placed = False
        for j in range(top_k):
            cid = int(top_idx[tok, j].item())
            if counts_list[cid] < R:
                cluster_ids[tok] = cid
                intra_ids[tok] = counts_list[cid]
                counts_list[cid] += 1
                placed = True
                break
        if not placed:
            overflow.append(tok)

    # Assign remaining overflow tokens to any cluster with free capacity
    free_c = 0
    for tok in overflow:
        while counts_list[free_c] >= R:
            free_c += 1
        cluster_ids[tok] = free_c
        intra_ids[tok] = counts_list[free_c]
        counts_list[free_c] += 1

    return cluster_ids.to(device), intra_ids.to(device)

"""High-Leverage Embedding Expansion Modules (Proposals 2, 3, and 4).

Implements:
  1. FoldableByteCNNPrior (Proposal 4):
       Training-only 2-layer depthwise-separable Byte-CNN over UTF-8 token bytes.
       Folds 100% into the static V x D embedding table at inference -> ZERO inference overhead!
  2. ConditionalMemoryBank (Proposal 3):
       Unified implementation of three 2025-2026 sparse conditional memory paradigms:
         - 'ple_gemma4'      : Gemma 4 Per-Layer 1-gram Embeddings (per-layer gated injection)
         - 'engram_deepseek' : DeepSeek Engram multi-head hashed 2/3-gram memory + causal conv
         - 'chorus_ple'      : Unified Chorus x FactorEngram x TN-gram x PLE
                               (ONE shared multi-granularity table bank: 1-gram + CP bigram
                                latents + hashed 2/3-gram, read once before Layer 0 and adapted
                                across layers via basis-level contextual gating!)
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Large odd/prime multipliers for deterministic collision-minimal polynomial rolling hashes
_HASH_PRIMES = (
    (1315423911, 2654435761, 2246822519),
    (3266489917, 668265263, 374761393),
    (2166136261, 16777619, 1000003),
    (1140071481, 2971215073, 15485863),
)


def _deterministic_ngram_hash(
    input_ids: torch.Tensor, order: int, head_idx: int, table_size: int
) -> torch.Tensor:
    """Compute causal n-gram hash indices in [0, table_size) for each position [B, T].

    Deterministic and depends ONLY on token IDs -> 100% prefetchable from Host DRAM/CXL!
    """
    B, T = input_ids.shape
    p0, p1, p2 = _HASH_PRIMES[head_idx % len(_HASH_PRIMES)]
    # Shift by +1 so real token 0 differs from BOS padding 0
    x0 = input_ids.to(torch.int64) + 1
    if order == 2:
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        h = (x0 * p0) ^ (x1 * p1)
    elif order == 3:
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)
        h = (x0 * p0) ^ (x1 * p1) ^ (x2 * p2)
    else:
        raise ValueError(f"Unsupported n-gram order: {order}")
    # Positive modulo into prime table size
    return torch.remainder(h.abs(), table_size)


class FoldableByteCNNPrior(nn.Module):
    """[Proposal 4] Foldable Byte-CNN Morphological Prior (STRICT ZERO INFERENCE OVERHEAD).

    Computes a morphological embedding correction from each token's UTF-8 byte sequence:
      E_eff[v] = E_id[v] + alpha * ByteCNN(UTF8Bytes(v))
    At serving time, call `fold_into_weight(E_id)` once -> collapses 100% into a standard
    static V x D embedding matrix with ZERO extra inference FLOPs, params, or latency!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_byte: int = 64,
        max_bytes: int = 16,
        vocab_bytes_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_byte = d_byte
        self.max_bytes = max_bytes

        byte_ids, lengths = self._load_or_synthesize_bytes(
            vocab_size, max_bytes, vocab_bytes_path
        )
        self.register_buffer("byte_ids", byte_ids.long())  # [V, L], 0..255 + 256=PAD
        mask = (byte_ids != 256).unsqueeze(-1).float()     # [V, L, 1]
        self.register_buffer("byte_mask", mask)
        self.register_buffer("inv_len", (1.0 / lengths.clamp(min=1).float()).unsqueeze(-1))

        # Tiny morphological encoder (~0.25M params!)
        self.byte_emb = nn.Embedding(257, d_byte, padding_idx=256)
        self.dw_conv1 = nn.Conv1d(d_byte, d_byte, kernel_size=3, padding=1, groups=d_byte)
        self.pw_conv1 = nn.Conv1d(d_byte, d_byte, kernel_size=1)
        self.dw_conv2 = nn.Conv1d(d_byte, d_byte, kernel_size=3, padding=1, groups=d_byte)
        self.proj = nn.Linear(d_byte * 2, d_model, bias=False)
        # Learnable residual gate initialized small so step 0 stays close to standard init
        self.alpha = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _load_or_synthesize_bytes(
        vocab_size: int, max_bytes: int, path: Optional[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if path and os.path.exists(path):
            blob = torch.load(path, map_location="cpu", weights_only=False)
            b_ids = blob["byte_ids"]
            lens = blob["lengths"]
            if b_ids.shape[0] >= vocab_size:
                return b_ids[:vocab_size, :max_bytes].clone(), lens[:vocab_size].clone()
            # Pad if requested vocab_size > cached table
            pad_n = vocab_size - b_ids.shape[0]
            b_pad = torch.full((pad_n, b_ids.shape[1]), 256, dtype=b_ids.dtype)
            b_pad[:, 0] = 0
            l_pad = torch.ones(pad_n, dtype=lens.dtype)
            return (
                torch.cat([b_ids, b_pad], dim=0)[:, :max_bytes],
                torch.cat([lens, l_pad], dim=0),
            )
        # Fallback for synthetic vocabularies in unit tests (base-256 decomposition of token id)
        ids = torch.arange(vocab_size, dtype=torch.long)
        b_ids = torch.full((vocab_size, max_bytes), 256, dtype=torch.int16)
        b_ids[:, 0] = (ids & 0xFF).to(torch.int16)
        b_ids[:, 1] = ((ids >> 8) & 0xFF).to(torch.int16)
        b_ids[:, 2] = ((ids >> 16) & 0xFF).to(torch.int16)
        lens = torch.full((vocab_size,), 3, dtype=torch.int16)
        return b_ids, lens

    def reset_parameters(self) -> None:
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.byte_emb.weight[256].zero_()
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02 / math.sqrt(self.d_byte))
        nn.init.constant_(self.alpha, 0.1)

    def encode_rows(self, row_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode byte sequences for `row_ids` (or full vocab if None) -> [N, d_model]."""
        if row_ids is None:
            b = self.byte_ids
            m = self.byte_mask
            inv_l = self.inv_len
        else:
            b = self.byte_ids[row_ids]
            m = self.byte_mask[row_ids]
            inv_l = self.inv_len[row_ids]

        x = self.byte_emb(b) * m.to(self.byte_emb.weight.dtype)  # [N, L, d_byte]
        xt = x.transpose(1, 2)  # [N, d_byte, L]
        h = F.silu(self.pw_conv1(self.dw_conv1(xt)))
        h = h + F.silu(self.dw_conv2(h))
        h = h.transpose(1, 2) * m.to(h.dtype)  # [N, L, d_byte]

        mean_pool = h.sum(dim=1) * inv_l.to(h.dtype)
        # Mask padded slots with large negative before max pool
        max_pool = h.masked_fill(m == 0, -1e4).max(dim=1).values
        feat = torch.cat([mean_pool, max_pool], dim=-1)
        out = self.proj(feat)
        # Entrywise RMS of rms_norm(out) is 1.0, so * 0.02 matches E_id's entrywise std (0.02)!
        return self.alpha.to(out.dtype) * F.rms_norm(out, (self.d_model,)) * 0.02

    def full_effective_weight(self, base_weight: torch.Tensor) -> torch.Tensor:
        """Return E_eff = E_id + alpha * ByteCNN(VocabBytes) for tied input+output training."""
        delta = self.encode_rows(None).to(base_weight.dtype)
        return base_weight + delta

    @torch.no_grad()
    def fold_into_weight(self, base_weight: torch.Tensor) -> torch.Tensor:
        """Fold morphological prior permanently into base_weight for ZERO inference overhead."""
        return self.full_effective_weight(base_weight).detach().clone()


class PerLayerAdapter(nn.Module):
    """Lightweight per-layer contextual gated injector (supports PLE, Engram, and Chorus-PLE)."""

    def __init__(
        self,
        d_model: int,
        d_mem: int,
        d_gate: int = 192,
        mode: str = "basis_gate",  # 'ple_gate' | 'engram_gate' | 'basis_gate'
    ) -> None:
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.d_mem = d_mem
        self.d_gate = d_gate

        if mode == "ple_gate":
            # Gemma 4 PLE style: gate = gelu(W_g h) * e_l -> RMSNorm -> W_o
            self.w_gate = nn.Linear(d_model, d_mem, bias=False)
            self.w_out = nn.Linear(d_mem, d_model, bias=False)
        elif mode == "engram_gate":
            # DeepSeek Engram style: scalar context gate + depthwise causal conv1d (k=4)
            self.w_k = nn.Linear(d_mem, d_model, bias=False)
            self.w_v = nn.Linear(d_mem, d_model, bias=False)
            self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
            self.w_out = nn.Linear(d_model, d_model, bias=False)
        elif mode in ("basis_gate", "scalar_gate"):
            # Chorus x FactorEngram: basis-level vector gating vs scalar-gate ablation
            self.w_q = nn.Linear(d_model, d_gate, bias=False)
            self.w_k = nn.Linear(d_mem, d_gate, bias=False)
            self.w_v = nn.Linear(d_mem, d_gate, bias=False)
            self.w_out = nn.Linear(d_gate, d_model, bias=False)
        else:
            raise ValueError(f"Unknown adapter mode: {mode}")

    def reset_parameters(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name == "w_out":
                    # Zero-init output proj so residual injection starts cleanly at identity!
                    nn.init.zeros_(mod.weight)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            elif isinstance(mod, nn.Conv1d):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def forward(self, h: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        # h: [B, T, d_model], mem: [B, T, d_mem]
        if self.mode == "ple_gate":
            g = F.gelu(self.w_gate(F.rms_norm(h, (self.d_model,))))
            fused = F.rms_norm(g * mem, (self.d_mem,))
            return self.w_out(fused)

        if self.mode == "engram_gate":
            q = F.rms_norm(h, (self.d_model,))
            k = F.rms_norm(self.w_k(mem), (self.d_model,))
            v = self.w_v(mem)
            # Scalar context-aware dot-product gate in (0, 1)
            score = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
            alpha = torch.sigmoid(score)
            gated_v = alpha * v
            # Causal depthwise conv1d (kernel=4, left-pad=3)
            vt = F.pad(gated_v.transpose(1, 2), (3, 0))
            conv_v = F.silu(self.conv(vt)).transpose(1, 2)
            return self.w_out(gated_v + conv_v)

        # basis_gate vs scalar_gate (ablation)
        q = F.rms_norm(self.w_q(h), (self.d_gate,))
        k = F.rms_norm(self.w_k(mem), (self.d_gate,))
        v = self.w_v(mem)
        if self.mode == "scalar_gate":
            gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_gate))
        else:
            gate = torch.sigmoid(q * k)
        return self.w_out(F.silu(gate * v))


class ConditionalMemoryBank(nn.Module):
    """Unified Sparse Conditional Memory Engine (Gemma 4 PLE / DeepSeek Engram / Chorus-PLE).

    All table addressing depends ONLY on input token IDs -> 100% deterministic single-step
    async prefetch from Host DRAM/CXL with <2% active compute FLOPs!
    """

    def __init__(
        self,
        mem_type: str,
        vocab_size: int,
        n_layers: int,
        d_model: int,
        target_sparse_params: int = 38_630_000,  # Default: exact Iso-Param vs onóna (38.63M)!
    ) -> None:
        super().__init__()
        self.mem_type = mem_type
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.inject_layers: List[int] = []
        self.sparse_tables = nn.ModuleList()
        self.adapters = nn.ModuleDict()

        if mem_type == "ple_gemma4":
            # Gemma 4 PLE: per-layer 1-gram embeddings across 8 evenly spaced layers
            self.inject_layers = [i for i in range(1, n_layers, 2)]  # [1,3,5,7,9,11,13,15]
            n_inj = len(self.inject_layers)
            # Pick d_ple so V * n_inj * d_ple ~= target_sparse_params (~96 for 38.6M)
            d_ple = max(32, int(round(target_sparse_params / (vocab_size * n_inj) / 16.0)) * 16)
            self.d_ple = d_ple
            # Packed table [V, n_inj * d_ple] looked up ONCE before layer 0!
            self.packed_ple = nn.Embedding(vocab_size, n_inj * d_ple)
            self.sparse_tables.append(self.packed_ple)
            for l_idx in self.inject_layers:
                self.adapters[str(l_idx)] = PerLayerAdapter(
                    d_model, d_ple, mode="ple_gate"
                )

        elif mem_type == "engram_deepseek":
            # DeepSeek Engram: 2 early-mid injection sites, each with 4 hashed 2/3-gram tables
            self.inject_layers = [min(2, n_layers - 1), min(6, n_layers - 1)]
            if self.inject_layers[0] == self.inject_layers[1]:
                self.inject_layers = [0]
            self.n_heads_per_site = 4  # 2 bigram + 2 trigram
            self.d_head = 32
            self.d_site = self.n_heads_per_site * self.d_head  # 128
            per_table_rows = max(
                1021,
                int(target_sparse_params // (len(self.inject_layers) * self.n_heads_per_site * self.d_head)),
            )
            # Make odd/prime-like for better hash dispersion
            if per_table_rows % 2 == 0:
                per_table_rows += 1
            self.table_size = per_table_rows
            self.site_tables = nn.ModuleDict()
            for l_idx in self.inject_layers:
                t_list = nn.ModuleList(
                    [nn.Embedding(self.table_size, self.d_head) for _ in range(self.n_heads_per_site)]
                )
                self.site_tables[str(l_idx)] = t_list
                self.sparse_tables.extend(t_list)
                self.adapters[str(l_idx)] = PerLayerAdapter(
                    d_model, self.d_site, mode="engram_gate"
                )

        elif mem_type in ("chorus_ple", "chorus_ple_nocp", "chorus_ple_scalar"):
            # Unified Chorus x FactorEngram x TN-gram x PLE (+ clean ablations: nocp, scalar):
            # ONE shared multi-granularity bank read ONCE before layer 0, adapted across odd layers!
            self.inject_layers = [i for i in range(1, n_layers, 2)]
            self.use_cp = (mem_type != "chorus_ple_nocp")
            self.d_unigram = 64
            self.d_cp = 64 if self.use_cp else 0
            self.n_hash_heads = 4  # 2 bigram + 2 trigram
            self.d_head = 32
            self.d_mem = self.d_unigram + self.d_cp + self.n_hash_heads * self.d_head  # 256 or 192

            self.unigram_tab = nn.Embedding(vocab_size, self.d_unigram)
            self.sparse_tables.append(self.unigram_tab)
            if self.use_cp:
                self.cp_curr = nn.Embedding(vocab_size, self.d_cp)
                self.cp_prev = nn.Embedding(vocab_size, self.d_cp)
                self.sparse_tables.extend([self.cp_curr, self.cp_prev])
                fixed_params = vocab_size * (self.d_unigram + 2 * self.d_cp)
            else:
                self.cp_curr = None
                self.cp_prev = None
                fixed_params = vocab_size * self.d_unigram

            rem_params = max(1_000_000, target_sparse_params - fixed_params)
            per_table_rows = max(1021, int(rem_params // (self.n_hash_heads * self.d_head)))
            if per_table_rows % 2 == 0:
                per_table_rows += 1
            self.table_size = per_table_rows

            self.hash_tables = nn.ModuleList(
                [nn.Embedding(self.table_size, self.d_head) for _ in range(self.n_hash_heads)]
            )
            self.sparse_tables.extend(self.hash_tables)

            ad_mode = "scalar_gate" if mem_type == "chorus_ple_scalar" else "basis_gate"
            for l_idx in self.inject_layers:
                self.adapters[str(l_idx)] = PerLayerAdapter(
                    d_model, self.d_mem, d_gate=192, mode=ad_mode
                )
        else:
            raise ValueError(f"Unknown mem_type: {mem_type}")

    def reset_parameters(self) -> None:
        for tab in self.sparse_tables:
            nn.init.normal_(tab.weight, mean=0.0, std=0.02)
        for ad in self.adapters.values():
            ad.reset_parameters()

    def prefetch(self, input_ids: torch.Tensor) -> Dict[int, torch.Tensor] | torch.Tensor:
        """Deterministic upfront lookup before Layer 0 (simulates single async DRAM prefetch)."""
        if self.mem_type == "ple_gemma4":
            B, T = input_ids.shape
            packed = self.packed_ple(input_ids)  # [B, T, n_inj * d_ple]
            packed = packed.view(B, T, len(self.inject_layers), self.d_ple)
            return {l_idx: packed[:, :, i, :] for i, l_idx in enumerate(self.inject_layers)}

        if self.mem_type == "engram_deepseek":
            # Precompute 2 bigram + 2 trigram hashes once
            h2_0 = _deterministic_ngram_hash(input_ids, 2, 0, self.table_size)
            h2_1 = _deterministic_ngram_hash(input_ids, 2, 1, self.table_size)
            h3_0 = _deterministic_ngram_hash(input_ids, 3, 2, self.table_size)
            h3_1 = _deterministic_ngram_hash(input_ids, 3, 3, self.table_size)
            hashes = (h2_0, h2_1, h3_0, h3_1)
            out: Dict[int, torch.Tensor] = {}
            for l_idx in self.inject_layers:
                tabs = self.site_tables[str(l_idx)]
                vecs = [tab(h) for tab, h in zip(tabs, hashes)]
                out[l_idx] = torch.cat(vecs, dim=-1)
            return out

        # chorus_ple (+ nocp / scalar ablations): ONE single shared vector u_t for ALL layers!
        parts = [self.unigram_tab(input_ids)]  # [B, T, 64]
        if self.use_cp:
            prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=0)
            parts.append(self.cp_curr(input_ids) * self.cp_prev(prev_ids))  # [B, T, 64]
        parts.extend([
            self.hash_tables[0](_deterministic_ngram_hash(input_ids, 2, 0, self.table_size)),
            self.hash_tables[1](_deterministic_ngram_hash(input_ids, 2, 1, self.table_size)),
            self.hash_tables[2](_deterministic_ngram_hash(input_ids, 3, 2, self.table_size)),
            self.hash_tables[3](_deterministic_ngram_hash(input_ids, 3, 3, self.table_size)),
        ])
        return torch.cat(parts, dim=-1)

    def inject_at_layer(
        self, layer_idx: int, h: torch.Tensor, prefetched: Dict[int, torch.Tensor] | torch.Tensor
    ) -> torch.Tensor:
        key = str(layer_idx)
        if key not in self.adapters:
            return h
        mem = prefetched[layer_idx] if isinstance(prefetched, dict) else prefetched
        return h + self.adapters[key](h, mem)

    def sparse_param_ids(self) -> set[int]:
        return {id(p) for tab in self.sparse_tables for p in tab.parameters()}

    def num_sparse_parameters(self) -> int:
        return sum(p.numel() for tab in self.sparse_tables for p in tab.parameters())

    def num_adapter_parameters(self) -> int:
        return sum(p.numel() for ad in self.adapters.values() for p in ad.parameters())

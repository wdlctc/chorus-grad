"""Exact arXiv:2611.10556v2 Tables 1 & 2 Evaluator (LAMBADA/WikiText-2 PPL + 8 Downstream Tasks).

Directly wraps `./eval_reference/paper_eval_reference.py` and the exact
cached `downstream_items/*.json` so all numbers are 100% apples-to-apples comparable with
arXiv:2611.10556v2 (HellaSwag, ARC-E, ARC-C, PIQA, BoolQ, SciQ, LAMBADA, MMLU + WikiText-2 PPL).

Usage on H100:
  python3 eval_paper_suite.py \
      --ckpt runs/scale_330m_40tpp/champ_330m/final_ckpt.pt \
      --out runs/scale_330m_40tpp/champ_330m/eval_8tasks.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.heads import build_head
from src.model import ModelConfig, WideGradLM


class PaperEvalWrapper(nn.Module):
    """Adapts WideGradLM.forward_inference(x) -> (logits, None) expected by paper_eval_reference."""

    def __init__(self, model: WideGradLM) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        return self.model.forward_inference(x), None


def load_model_from_ckpt(ckpt_path: str, device: str = "cuda") -> tuple[WideGradLM, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(ck["config"])
    # Handle exported checkpoints where byte_prior was already folded into head.weight
    sd = ck.get("model", ck.get("state_dict"))
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}

    if raw_cfg.get("head_type") == "foldable_byte_tied" and not any(
        k.startswith("head.byte_prior.") for k in sd
    ):
        raw_cfg["head_type"] = "standard"
    elif raw_cfg.get("head_type") == "champion_grad_byte_sigsm" and not any(
        k.startswith("head.byte_prior.") for k in sd
    ):
        raw_cfg["head_type"] = "grad_tied_sigsoftmax"

    # Filter only valid ModelConfig fields
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    cfg_clean = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = ModelConfig(**cfg_clean)
    model = WideGradLM(cfg, build_head(cfg))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, raw_cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Exact arXiv:2611.10556v2 8-Task + PPL Evaluator")
    p.add_argument("--ckpt", type=str, required=True, help="Path to final_ckpt.pt or served_model_zero_overhead.pt")
    p.add_argument("--out", type=str, default="", help="Output JSON path (defaults next to ckpt)")
    p.add_argument(
        "--ref_dir",
        type=str,
        default="./eval_reference",
        help="Directory containing paper_eval_reference.py and downstream_items/",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--skip_ppl", action="store_true")
    p.add_argument("--skip_downstream", action="store_true")
    args = p.parse_args()

    os.environ["HF_DATASETS_CACHE"] = os.path.join(args.ref_dir, "datasets")
    sys.path.insert(0, args.ref_dir)
    if os.path.isdir("./external/onona_arch"):
        sys.path.insert(0, "./external/onona_arch")
    import tiktoken
    import paper_eval_reference as ref

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.time()
    model, raw_cfg = load_model_from_ckpt(args.ckpt, device=args.device)
    wrapper = PaperEvalWrapper(model).to(args.device).eval()
    enc = tiktoken.get_encoding("gpt2")
    seq_len = int(raw_cfg.get("max_seq_len", 1024))

    out_path = Path(args.out) if args.out else Path(args.ckpt).parent / "eval_paper_suite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "ckpt": args.ckpt,
        "head_type": raw_cfg.get("head_type"),
        "mem_type": raw_cfg.get("mem_type", "none"),
        "params": model.count_parameters(),
        "ppl": {},
        "tasks": {},
    }

    with torch.inference_mode():
        if not args.skip_ppl:
            ts = time.time()
            wt = ref.wikitext_ppl(wrapper, enc, args.device, seq_len)
            res["ppl"]["wikitext2_word_ppl"] = float(wt["word_ppl"])
            print(f"[PPL] WikiText-2 word PPL = {wt['word_ppl']:.3f} ({time.time()-ts:.1f}s)", flush=True)

            ts = time.time()
            lb_path = Path(args.ref_dir) / "downstream_items" / "lambada_openai.json"
            lb_items = json.loads(lb_path.read_text()) if lb_path.exists() else ref.load_task("lambada_openai")
            lb = ref.evaluate(wrapper, enc, "lambada_openai", lb_items, args.device, seq_len)
            lb_ppl = math.exp(-sum(lb["per_item_margin"]) / lb["n"])
            res["ppl"]["lambada_word_ppl"] = float(lb_ppl)
            res["tasks"]["lambada_openai"] = {"accuracy": float(lb["headline"]), "n": int(lb["n"])}
            print(
                f"[PPL+ACC] LAMBADA word PPL = {lb_ppl:.3f} | acc = {lb['headline']*100:.2f}% ({time.time()-ts:.1f}s)",
                flush=True,
            )

        if not args.skip_downstream:
            for task in ref.TASKS:
                if task in res["tasks"]:
                    continue
                ts = time.time()
                t_path = Path(args.ref_dir) / "downstream_items" / f"{task}.json"
                items = json.loads(t_path.read_text()) if t_path.exists() else ref.load_task(task)
                r = ref.evaluate(wrapper, enc, task, items, args.device, seq_len)
                res["tasks"][task] = {"accuracy": float(r["headline"]), "n": int(r["n"])}
                print(
                    f"[TASK] {task:<16}: {r['headline']*100:6.2f}% (n={r['n']}, {time.time()-ts:.1f}s)",
                    flush=True,
                )

            if len(res["tasks"]) == len(ref.TASKS):
                avg = sum(res["tasks"][t]["accuracy"] for t in ref.TASKS) / float(len(ref.TASKS))
                res["eight_task_avg_pct"] = round(avg * 100.0, 2)
                print(f"\n=== 8-TASK AVERAGE: {avg*100:.2f}% (total {time.time()-t0:.1f}s) ===", flush=True)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved evaluation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

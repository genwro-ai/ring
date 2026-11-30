"""
Firing statistics of the FLUX SAEs on one model (the base model or a voter), computed while generating,
without caching activations.

Generation follows the activation cache (CacheActivationsRunner): the prompt set shuffled with seed 42,
generator seed `seed + batch_idx`, a 28-step schedule stopped after `--num_steps` steps, 512 px,
guidance 3.5, T5 length 256. The paper uses --num_steps 28 and the first 2000 shuffled prompts (--limit).

Per block the script records the firing frequency of every feature: the fraction of image tokens x steps
where the feature is active, averaged over the concept prompts (`<block>__anchor_freq`) and over the
generic prompts (`<block>__neutral_freq`). The keys `<block>__anchor` / `<block>__neutral` hold the share
of prompts on which the feature is active anywhere, which saturates on FLUX and is not used by RING.
It also reports the FVU of each SAE on this model's activations: an SAE trained on the base model can be
out of distribution on an edited model, and select_features.py refuses such voters.

Writes <out_dir>/firing_rates.npz and <out_dir>/identify_stats.json.
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

from ring.hooked_model.utils import locate_block
from ring.sae.sae import Sae
from ring.scripts.flux_checkpoint_generate import load_pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="black-forest-labs/FLUX.1-dev", help="HF id or a local directory")
    # the voter: at most one of --esd_checkpoint, --transformer_repo, --peft_adapter, --lora_weights (none: the base model)
    p.add_argument("--esd_checkpoint", type=Path)
    p.add_argument("--esd_root", type=Path)
    p.add_argument("--transformer_repo")
    p.add_argument("--transformer_revision", default=None)
    p.add_argument("--peft_adapter", type=Path, help="PEFT adapter directory, merged into the transformer")
    p.add_argument("--lora_weights", help="diffusers LoRA, fused into the transformer")
    p.add_argument("--device", default="cuda")
    p.add_argument("--label", required=True, help="model key, e.g. base / esd / gem")
    p.add_argument("--sae", nargs="+", required=True, help="hookpoint=path/to/sae_dir")
    p.add_argument("--prompts_csv", type=Path, required=True)
    p.add_argument("--anchor_value", default="anchor")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_steps", type=int, default=7)
    p.add_argument("--num_inference_steps", type=int, default=28)
    p.add_argument("--guidance_scale", type=float, default=3.5)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--max_sequence_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="first N shuffled prompts (smoke)")
    return p.parse_args()


def shuffled_rows(prompts_csv: Path, seed: int) -> list[dict]:
    """Rows in the order CacheActivationsRunner used (HF shuffle, same seed)."""
    with open(prompts_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    order = Dataset.from_dict({"i": list(range(len(rows)))}).shuffle(seed=seed)["i"]
    return [rows[i] for i in order]


class BlockStats:
    """Per-batch presence (OR over tokens and steps), firing frequency and running FVU for one SAE."""

    def __init__(self, sae: Sae):
        self.sae = sae
        self.presence = None
        self.freq = None
        self.err = 0.0
        self.var = 0.0

    @torch.no_grad()
    def hook(self, module, inp, out):
        hid = out[1]
        b, t, d = hid.shape
        x, _, _ = self.sae.preprocess_input(hid.float())
        top_acts, top_idx = self.sae.select_topk(self.sae.pre_acts(x))
        rec = self.sae.decode(top_acts, top_idx).float()
        xf = x.float()
        self.err += (rec - xf).pow(2).sum().item()
        self.var += (xf - xf.mean(0)).pow(2).sum().item()
        hits = torch.zeros(b, self.sae.num_latents, dtype=torch.int32, device=hid.device)
        hits.scatter_add_(1, top_idx.view(b, -1), (top_acts > 0).view(b, -1).to(torch.int32))
        step_pres = hits > 0
        self.presence = step_pres if self.presence is None else self.presence | step_pres
        step_freq = hits.float() / t
        self.freq = step_freq if self.freq is None else self.freq + step_freq


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = shuffled_rows(args.prompts_csv, args.seed)
    if args.limit:
        rows = rows[: args.limit]
    is_anchor = np.array([r.get("stratum", "") == args.anchor_value for r in rows])

    pipe, ckpt_sha, ckpt_meta, edit_sha = load_pipeline(args)
    saes, stats, counts = {}, {}, {}
    for spec in args.sae:
        h, path = spec.split("=", 1)
        saes[h] = Sae.load_from_disk(path, device=args.device).eval()
        stats[h] = BlockStats(saes[h])
        counts[h] = {k: torch.zeros(saes[h].num_latents, dtype=torch.float64, device=args.device)
                     for k in ("anchor", "neutral", "anchor_freq", "neutral_freq")}
    handles = [locate_block(h, pipe.transformer).register_forward_hook(stats[h].hook) for h in saes]

    def stop(p, step, t, kw):
        if step + 1 >= args.num_steps:
            p._interrupt = True
        return kw

    n_batches = (len(rows) + args.batch_size - 1) // args.batch_size
    try:
        for bi in range(n_batches):
            chunk = rows[bi * args.batch_size : (bi + 1) * args.batch_size]
            flags = torch.from_numpy(is_anchor[bi * args.batch_size : (bi + 1) * args.batch_size])
            for s in stats.values():
                s.presence = None
                s.freq = None
            pipe(
                prompt=[r["prompt"] for r in chunk],
                generator=torch.Generator(device=args.device).manual_seed(args.seed + bi),
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                max_sequence_length=args.max_sequence_length,
                output_type="latent",
                callback_on_step_end=stop,
            )
            for h, s in stats.items():
                f = flags.to(s.presence.device)
                counts[h]["anchor"] += s.presence[f].sum(0).double()
                counts[h]["neutral"] += s.presence[~f].sum(0).double()
                per_prompt_freq = s.freq.double() / args.num_steps
                counts[h]["anchor_freq"] += per_prompt_freq[f].sum(0)
                counts[h]["neutral_freq"] += per_prompt_freq[~f].sum(0)
            if bi % 25 == 0:
                log.info("batch %d/%d", bi + 1, n_batches)
    finally:
        for hd in handles:
            hd.remove()

    n_a, n_n = int(is_anchor.sum()), int((~is_anchor).sum())
    rates = {}
    for h in saes:
        rates[f"{h}__anchor"] = (counts[h]["anchor"] / max(n_a, 1)).cpu().numpy()
        rates[f"{h}__neutral"] = (counts[h]["neutral"] / max(n_n, 1)).cpu().numpy()
        rates[f"{h}__anchor_freq"] = (counts[h]["anchor_freq"] / max(n_a, 1)).cpu().numpy()
        rates[f"{h}__neutral_freq"] = (counts[h]["neutral_freq"] / max(n_n, 1)).cpu().numpy()
    np.savez_compressed(args.out_dir / "firing_rates.npz", **rates)
    summary = {
        "label": args.label,
        "prompts": {"anchor": n_a, "neutral": n_n},
        "num_steps": args.num_steps,
        "fvu_normalized": {h: s.err / s.var for h, s in stats.items()},
        "sae": {h: str(p) for h, p in (spec.split("=", 1) for spec in args.sae)},
        "edit": {
            "esd_checkpoint": str(args.esd_checkpoint) if args.esd_checkpoint else None,
            "esd_checkpoint_sha256": ckpt_sha,
            "peft_adapter": str(args.peft_adapter) if args.peft_adapter else None,
            "lora_weights": str(args.lora_weights) if args.lora_weights else None,
            "transformer_repo": args.transformer_repo,
            "transformer_revision": args.transformer_revision,
            "edit_sha256": edit_sha,
        },
        "base_anchor_present_at_0.10": {
            h: int((rates[f"{h}__anchor"] > 0.10).sum()) for h in saes
        },
    }
    (args.out_dir / "identify_stats.json").write_text(json.dumps(summary, indent=2))
    log.info("done: %s", json.dumps(summary["fvu_normalized"]))


if __name__ == "__main__":
    main()

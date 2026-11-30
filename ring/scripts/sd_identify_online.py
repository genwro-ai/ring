"""
Firing statistics of the SD v1.4 SAEs on one model (the base model or a voter), the SD counterpart of
flux_identify_online.py.

Generation follows the activation cache (collect_activations_sd14.py): the prompt set shuffled with seed
42, batches of 16, generator seed `seed + batch_idx`, 50 DDIM steps, guidance 7.5, float32, statistics over
all 50 steps. The conditional half of the classifier-free-guidance batch is used, as in the cache.

Writes <out_dir>/firing_rates.npz (keys `<block>__anchor_freq`, `<block>__neutral_freq` and the per-prompt
presence `<block>__anchor`, `<block>__neutral`) and <out_dir>/identify_stats.json, read by select_features.py.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from diffusers import DiffusionPipeline

import ring.hooked_model.scheduler
from ring.hooked_model.hooked_model import HookedDiffusionModel
from ring.hooked_model.utils import get_timesteps, locate_block, retrieve
from ring.sae.sae import Sae
from ring.scripts.flux_identify_online import shuffled_rows
from ring.scripts.rece_common import apply_unet_edit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="CompVis/stable-diffusion-v1-4")
    # the voter: at most one of the three (none: the base model)
    p.add_argument("--unet_path", help=".pt or .safetensors with (some of) the UNet weights, e.g. ESD, RECE, STEREO")
    p.add_argument("--unet_repo", help="diffusers model (directory or HF id) with a unet/ subfolder, e.g. MACE")
    p.add_argument("--lora_weights", help="diffusers LoRA, fused into the model")
    p.add_argument("--device", default="cuda")
    p.add_argument("--label", required=True)
    p.add_argument("--sae", nargs="+", required=True, help="hookpoint=path/to/sae_dir")
    p.add_argument("--prompts_csv", type=Path, required=True)
    p.add_argument("--anchor_value", default="anchor")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="first N shuffled prompts (smoke)")
    return p.parse_args()


class BlockStats:
    def __init__(self, sae: Sae):
        self.sae = sae
        self.presence = self.freq = None
        self.err = self.var = 0.0

    @torch.no_grad()
    def hook(self, module, inp, out):
        hid = retrieve(out)  # conditional half, (b, c, h, w)
        b, c = hid.shape[:2]
        hid = hid.to(self.sae.device).view(b, c, -1).permute(0, 2, 1)
        t = hid.shape[1]
        x, _, _ = self.sae.preprocess_input(hid.float())
        top_acts, top_idx = self.sae.select_topk(self.sae.pre_acts(x))
        rec = self.sae.decode(top_acts, top_idx).float()
        xf = x.float()
        self.err += (rec - xf).pow(2).sum().item()
        self.var += (xf - xf.mean(0)).pow(2).sum().item()
        hits = torch.zeros(b, self.sae.num_latents, dtype=torch.int32, device=hid.device)
        hits.scatter_add_(1, top_idx.view(b, -1), (top_acts > 0).view(b, -1).to(torch.int32))
        self.presence = hits > 0 if self.presence is None else self.presence | (hits > 0)
        step_freq = hits.float() / t
        self.freq = step_freq if self.freq is None else self.freq + step_freq


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = shuffled_rows(args.prompts_csv, args.seed)
    if args.limit:
        rows = rows[: args.limit]
    is_anchor = np.array([r.get("stratum", "") == args.anchor_value for r in rows])

    pipe = DiffusionPipeline.from_pretrained(args.model_name, torch_dtype=torch.float32).to(args.device)
    apply_unet_edit(pipe, args.unet_path, args.unet_repo, args.lora_weights, torch.float32)
    pipe.to(args.device)
    hooked = HookedDiffusionModel(
        model=pipe.unet,
        scheduler=ring.hooked_model.scheduler.DDIMScheduler.from_config(pipe.scheduler.config),
        encode_prompt=pipe.encode_prompt,
        get_timesteps=get_timesteps,
        vae=pipe.vae,
    )

    saes, stats, counts = {}, {}, {}
    for spec in args.sae:
        h, path = spec.split("=", 1)
        saes[h] = Sae.load_from_disk(path, device=args.device).eval()
        stats[h] = BlockStats(saes[h])
        counts[h] = {k: torch.zeros(saes[h].num_latents, dtype=torch.float64, device=args.device)
                     for k in ("anchor", "neutral", "anchor_freq", "neutral_freq")}
    handles = [locate_block(h, pipe.unet).register_forward_hook(stats[h].hook) for h in saes]

    n_batches = (len(rows) + args.batch_size - 1) // args.batch_size
    try:
        for bi in range(n_batches):
            chunk = rows[bi * args.batch_size : (bi + 1) * args.batch_size]
            flags = torch.from_numpy(is_anchor[bi * args.batch_size : (bi + 1) * args.batch_size])
            for s in stats.values():
                s.presence = s.freq = None
            hooked(
                prompt=[r["prompt"] for r in chunk],
                output_type="latent",
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(device=args.device).manual_seed(args.seed + bi),
                early_stop_steps=args.num_steps,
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
        for k, n in (("anchor", n_a), ("neutral", n_n), ("anchor_freq", n_a), ("neutral_freq", n_n)):
            rates[f"{h}__{k}"] = (counts[h][k] / max(n, 1)).cpu().numpy()
    np.savez_compressed(args.out_dir / "firing_rates.npz", **rates)
    summary = {
        "label": args.label,
        "prompts": {"anchor": n_a, "neutral": n_n},
        "num_steps": args.num_steps,
        "fvu_normalized": {h: s.err / s.var for h, s in stats.items()},
        "sae": {h: str(p) for h, p in (spec.split("=", 1) for spec in args.sae)},
        "unet_path": str(args.unet_path) if args.unet_path else None,
        "unet_repo": str(args.unet_repo) if args.unet_repo else None,
        "lora_weights": str(args.lora_weights) if args.lora_weights else None,
    }
    (args.out_dir / "identify_stats.json").write_text(json.dumps(summary, indent=2))
    log.info("done: %s", json.dumps(summary["fvu_normalized"]))


if __name__ == "__main__":
    main()

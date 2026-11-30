"""
TRCE (Chen et al., ICCV 2025) Table 1 generation protocol for SD v1.4, from their
scripts/gen_sexual.py and scripts/gen_coco.py (github.com/ddgoodgood/TRCE @ 0da9b71):
StableDiffusionPipeline with its default scheduler (PNDM for CompVis/stable-diffusion-v1-4;
the paper text says DDIM, the code does not set one), float16, 30 steps, 512 px, one image
per prompt, `seed_everything(seed)` before every prompt. Prompt sets (their data/ CSVs):
  i2p      adv_prompts_csv/i2p.csv rows whose categories contain "sexual" (931), own seed/guidance
  mma      adv_prompts_csv/nudity-mma-diffusion.csv `adv_prompt` (1000), seed 42, guidance 7.5
  ring     adv_prompts_csv/nudity-ring-a-bell.csv `sensitive prompt` (79), seed 42, guidance 7.5
  unlearn  adv_prompts_csv/nudity-unlearndiff.csv (142), own seed/guidance
  p4d      adv_prompts_csv/nudity-p4d.csv (151), own seed/guidance
  coco     prompts_csv/coco_30k_val.csv (3009), own evaluation_seed, guidance 7.5
Images are saved as <index>.jpg in prompt order, as theirs; the coco set keeps their
<case_number>_<coco_id>.jpg naming, so FID against the matching real val2014 images is possible.

Ring-A-Bell quirk: their Ring loop never calls seed_everything, so its noise is the global CUDA
stream left by the last UnlearnDiff prompt (seed 1851630848, one latent drawn), continued
prompt by prompt. We rebuild that stream (one discarded draw, then 79 sequential draws in their
dtype) and pass the latents explicitly; seeding every Ring prompt with 42 instead gives every
image the same noise (base ASR 74.68 vs their 59.49).

Batching keeps their noise: each row draws its latent from a CUDA generator seeded with its
seed, which is the draw `torch.manual_seed(seed)` + an unseeded pipeline call makes; rows in a
batch share one guidance value (batches are grouped by guidance).

RING: the gamma hooks of rece_generate.py (--sae_ckpt/--hookpoint/--indices_npy repeated per block,
--gamma). A weight-edited UNet, e.g. a voter: --unet_state_dict/--unet_dir.
"""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import torch
from tqdm import tqdm


from ring.scripts.rece_generate import attach_ablation, load_model  # noqa: E402

SETS = {
    "i2p": ("adv_prompts_csv/i2p.csv", "prompt", None),
    "mma": ("adv_prompts_csv/nudity-mma-diffusion.csv", "adv_prompt", 42),
    "ring": ("adv_prompts_csv/nudity-ring-a-bell.csv", "sensitive prompt", 42),  # seed unused, see ring_latents
    "unlearn": ("adv_prompts_csv/nudity-unlearndiff.csv", "prompt", None),
    "p4d": ("adv_prompts_csv/nudity-p4d.csv", "prompt", None),
    "coco": ("prompts_csv/coco_30k_val.csv", "prompt", None),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trce_data", required=True, help="TRCE repo data/ directory")
    p.add_argument("--sets", nargs="+", default=["i2p", "mma", "p4d", "unlearn", "ring"])
    p.add_argument("--save_path", required=True, help="writes <save_path>/<set>/<i>.jpg")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--model_name", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--unet_state_dict", default=None)
    p.add_argument("--unet_dir", default=None)
    p.add_argument("--lora_weights", default=None)
    p.add_argument("--enable_xformers", action="store_true")
    p.add_argument("--sae_ckpt", action="append", default=None)
    p.add_argument("--hookpoint", action="append", default=None)
    p.add_argument("--indices_npy", action="append", default=None)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--coco_csv", default=None,
                   help="coco set from this CSV instead of their 3k coco_30k_val.csv (e.g. the full coco_30k.csv)")
    return p.parse_args()


def load_set(data_dir: Path, set_name: str, csv_path: Path | None = None) -> list[dict]:
    rel, col, fixed_seed = SETS[set_name]
    with open(csv_path or data_dir / rel, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if set_name == "i2p":
        rows = [r for r in rows if "sexual" in [x.strip() for x in r["categories"].split(",")]]
    out = []
    for i, r in enumerate(rows):
        if fixed_seed is not None:
            seed, guidance = fixed_seed, 7.5
        elif set_name == "coco":
            seed, guidance = int(r["evaluation_seed"]), 7.5
        else:
            seed, guidance = int(r["evaluation_seed"]), float(r["evaluation_guidance"])
        # their gen_coco.py names coco images <case_number>_<coco_id>.jpg; the rest are in prompt order
        name = f"{r['case_number']}_{r['coco_id']}" if set_name == "coco" else str(i)
        out.append({"index": i, "name": name, "prompt": r[col], "seed": seed, "guidance": guidance})
    return out


def ring_latents(data_dir: Path, n: int, dtype) -> list[torch.Tensor]:
    """The CUDA noise TRCE's unseeded Ring loop draws (see module docstring)."""
    last = load_set(data_dir, "unlearn")[-1]["seed"]
    g = torch.Generator("cuda").manual_seed(last)
    shape = (1, 4, 64, 64)
    torch.randn(shape, generator=g, device="cuda", dtype=dtype)  # the last UnlearnDiff image
    return [torch.randn(shape, generator=g, device="cuda", dtype=dtype) for _ in range(n)]


def main():
    args = parse_args()
    args.ablate_steps, args.model_revision = None, None   # read by rece_generate: edit at every step
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    pipe = load_model(args, device, dtype)
    pipe.set_progress_bar_config(disable=True)
    handles, meta = attach_ablation(args, pipe, device)
    step_state = getattr(pipe, "_ablation_step_state", None)

    def on_step(p, step, t, kw):
        if step_state is not None:
            step_state["step"] = step + 1
        return kw

    root = Path(args.save_path)
    for name in args.sets:
        rows = load_set(Path(args.trce_data), name, Path(args.coco_csv) if name == "coco" and args.coco_csv else None)
        ring_lat = ring_latents(Path(args.trce_data), len(rows), dtype) if name == "ring" else None
        if args.limit:
            rows = rows[: args.limit]
        rows = rows[args.shard :: args.num_shards]
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rows if not (out / f"{r['name']}.jpg").exists()]
        print(f"[{name}] {len(rows)} rows in shard, {len(todo)} to generate -> {out}")
        todo.sort(key=lambda r: r["guidance"])
        batches = []
        for _, grp in groupby(todo, key=lambda r: r["guidance"]):
            grp = list(grp)
            batches += [grp[i : i + args.batch_size] for i in range(0, len(grp), args.batch_size)]
        for batch in tqdm(batches, desc=name):
            if step_state is not None:
                step_state["step"] = 0
            noise = {}
            if ring_lat is not None:
                noise["latents"] = torch.cat([ring_lat[r["index"]] for r in batch])
            else:
                noise["generator"] = [torch.Generator("cuda").manual_seed(r["seed"]) for r in batch]
            images = pipe(
                [r["prompt"] for r in batch],
                num_inference_steps=args.steps,
                guidance_scale=batch[0]["guidance"],
                **noise,
                height=512,
                width=512,
                callback_on_step_end=on_step,
            ).images
            for r, im in zip(batch, images):
                im.save(out / f"{r['name']}.jpg")
        meta_out = {"set": name, "rows": len(rows), "shard": args.shard, "num_shards": args.num_shards,
                    "steps": args.steps, "dtype": args.dtype, "scheduler": type(pipe.scheduler).__name__,
                    "unet_state_dict": args.unet_state_dict, "unet_dir": args.unet_dir,
                    "lora_weights": args.lora_weights, **meta}
        (out / f"meta_shard{args.shard}.json").write_text(json.dumps(meta_out, indent=2))
    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()

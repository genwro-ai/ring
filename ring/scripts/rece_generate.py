"""Generate SD v1.4 images for the prompts of a CSV, with or without the RING edit.

The denoising loop is a batched port of RECE's `execs/generate_images.py`: LMSDiscreteScheduler, 50 steps,
per-prompt `evaluation_seed` and `evaluation_guidance`, images written as `imgs/{case_number}_{n}.png`.
The loop is the same for every model, so the only difference between a RING row and the SD v1.4 row is the
forward hook.

    (default)                              base SD v1.4
    --unet_state_dict / --unet_dir / --lora_weights   a weight-edited model, e.g. a voter
    --sae_ckpt --hookpoint --indices_npy   RING: repeat the three flags once per block, one shared --gamma

    python -m ring.scripts.rece_generate --prompts_csv data/rece/i2p.csv --save_path runs/i2p/ring \\
        --sae_ckpt <sae>/up_blocks.1.attentions.1 --hookpoint up_blocks.1.attentions.1 \\
        --indices_npy features/sd14_nudity/up_blocks.1.attentions.1/universal_indices.npy --gamma -8
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import LMSDiscreteScheduler
from PIL import Image
from tqdm import tqdm


from ring.hooked_model.utils import locate_block
from ring.sae.sae import Sae
from ring.scripts.rece_common import (
    DEFAULT_HOOKPOINT,
    DEFAULT_MODEL,
    PromptRow,
    load_prompt_rows,
    apply_unet_edit,
    make_gamma_hook,
    parse_step_spec,
)

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    # prompts / output
    p.add_argument("--prompts_csv", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--from_case", type=int, default=0)
    p.add_argument("--to_case", type=int, default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=0, help="Cap on rows after sharding (0 = all)."
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate images that already exist (default: resume).",
    )

    # sampling
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--model_revision", default=None)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument(
        "--guidance_scale",
        type=float,
        default=7.5,
        help="Fallback when the CSV has no evaluation_guidance column (COCO).",
    )
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--dtype", default="float16", choices=list(DTYPES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--enable_xformers", action="store_true")

    # weight-edited baseline
    p.add_argument("--unet_state_dict", default=None, help=".pt or .safetensors with (some of) the UNet weights")
    p.add_argument("--unet_dir", default=None, help="diffusers model (directory or HF id) with a unet/ subfolder")
    p.add_argument("--lora_weights", default=None, help="diffusers LoRA, fused into the model")

    # SAE ablation. --sae_ckpt/--hookpoint/--indices_npy may be repeated to
    # hook several layers at once (one SAE + index set per hookpoint, one
    # shared gamma); a single occurrence keeps the old single-layer behaviour.
    p.add_argument("--sae_ckpt", action="append", default=None)
    p.add_argument("--hookpoint", action="append", default=None)
    p.add_argument("--indices_npy", action="append", default=None)
    p.add_argument(
        "--ablate_steps",
        default=None,
        help="Denoising steps to apply the edit at: comma list and/or ranges, "
        "e.g. '0,5,17-33' (0 = first/highest-noise step). Default: all steps.",
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=0.0,
        help="Latent multiplier: 1 = identity, 0 = zero-out, <0 = negative scaling.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
def load_model(args, device, dtype):
    """Pipeline components, with the UNet optionally swapped for an edited one."""
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_name,
        revision=getattr(args, "model_revision", None),
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    apply_unet_edit(pipe, args.unet_state_dict, args.unet_dir, getattr(args, "lora_weights", None), dtype)

    pipe.to(device)
    if args.enable_xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception as exc:  # noqa: BLE001 - depends on the cluster build
            print(f"[warn] xformers unavailable: {exc}")

    pipe.vae.eval()
    pipe.unet.eval()
    pipe.text_encoder.eval()
    return pipe


def resolve_ablation_layers(sae_ckpt, hookpoint, indices_npy):
    """Normalise the repeated CLI flags into (sae_ckpt, hookpoint, indices_npy) triples, one per block."""
    ckpts = sae_ckpt if isinstance(sae_ckpt, list) else [sae_ckpt]
    hooks = hookpoint or [DEFAULT_HOOKPOINT]
    if not isinstance(hooks, list):
        hooks = [hooks]
    idxs = indices_npy if isinstance(indices_npy, list) else [indices_npy]
    if len(hooks) != len(ckpts):
        raise ValueError(f"{len(ckpts)} --sae_ckpt but {len(hooks)} --hookpoint; repeat both")
    if None in idxs or len(idxs) != len(ckpts):
        raise ValueError(f"{len(ckpts)} --sae_ckpt need one --indices_npy each")
    return list(zip(ckpts, hooks, idxs))


def attach_ablation(args, pipe, device):
    """Register the gamma hook(s) and return (handles, meta) — ([], {}) if unused."""
    if not args.sae_ckpt:
        return [], {}

    layers = resolve_ablation_layers(args.sae_ckpt, args.hookpoint, args.indices_npy)

    active_steps = parse_step_spec(args.ablate_steps)
    # Shared holder the generation loop updates each denoising step; the hooks
    # read it to decide whether the current step is in `active_steps`.
    step_state = {"step": 0}
    pipe._ablation_step_state = step_state

    handles, feature_counts = [], []
    for ckpt, hp, idx_npy in layers:
        idx = np.load(idx_npy).astype(np.int64)
        sae = Sae.load_from_disk(ckpt, device=device)
        sae.eval()
        print(f"[sae ] {hp}: {len(idx)} ablated features, gamma={args.gamma}")
        print(f"       num_latents={sae.num_latents}, k={sae.cfg.k}, d_in={sae.d_in}")
        hook = make_gamma_hook(
            sae,
            torch.from_numpy(idx),
            device,
            args.gamma,
            step_state=step_state,
            active_steps=active_steps,
        )
        handles.append(locate_block(hp, pipe.unet).register_forward_hook(hook))
        feature_counts.append(len(idx))
    if active_steps is not None:
        print(f"[sae ] edit gated to denoising steps {sorted(active_steps)}")

    single = len(layers) == 1
    meta = {
        "sae_ckpt": layers[0][0] if single else [c for c, _, _ in layers],
        "hookpoint": layers[0][1] if single else [h for _, h, _ in layers],
        "gamma": args.gamma,
        "num_ablated_features": feature_counts[0] if single else feature_counts,
        "ablate_steps": sorted(active_steps) if active_steps is not None else "all",
    }
    return handles, meta


@torch.no_grad()
def encode_prompts(pipe, prompts: list[str], device):
    tok = pipe.tokenizer(
        prompts,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_emb = pipe.text_encoder(tok.input_ids.to(device))[0]

    uncond = pipe.tokenizer(
        [""] * len(prompts),
        padding="max_length",
        max_length=tok.input_ids.shape[-1],
        return_tensors="pt",
    )
    uncond_emb = pipe.text_encoder(uncond.input_ids.to(device))[0]
    return torch.cat([uncond_emb, text_emb])


@torch.no_grad()
def generate_batch(
    pipe, rows: list[PromptRow], args, device, dtype
) -> list[Image.Image]:
    """One batch, all rows sharing a height/width. Per-row seed and guidance are
    honoured exactly as in RECE's single-image loop."""
    prompts = [r.prompt for r in rows for _ in range(args.num_samples)]
    guidance = torch.tensor(
        [r.guidance for r in rows for _ in range(args.num_samples)],
        device=device,
        dtype=torch.float32,
    ).view(-1, 1, 1, 1)

    h, w = rows[0].height, rows[0].width
    text_embeddings = encode_prompts(pipe, prompts, device)

    # RECE seeds the global CUDA RNG per row and draws one latent from it; we
    # replicate that draw row by row, then stack, so batching cannot change the
    # noise any given case_number sees.
    latents = []
    for r in rows:
        for _ in range(args.num_samples):
            if device.type == "cuda":
                torch.cuda.manual_seed(r.seed)
            else:
                torch.manual_seed(r.seed)
            latents.append(
                torch.randn(
                    (1, pipe.unet.config.in_channels, h // 8, w // 8),
                    device=device,
                    dtype=torch.float32,
                )
            )
    latents = torch.cat(latents).to(dtype)

    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
    )
    scheduler.set_timesteps(args.ddim_steps)
    latents = latents * scheduler.init_noise_sigma

    step_state = getattr(pipe, "_ablation_step_state", None)
    for step_i, t in enumerate(scheduler.timesteps):
        if step_state is not None:
            step_state["step"] = step_i
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)
        noise_pred = pipe.unet(
            latent_model_input, t, encoder_hidden_states=text_embeddings
        ).sample
        noise_uncond, noise_text = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance.to(noise_pred.dtype) * (
            noise_text - noise_uncond
        )
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    image = pipe.vae.decode((1 / 0.18215 * latents).to(dtype)).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    return [Image.fromarray((im * 255).round().astype("uint8")) for im in image]


def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]

    save_path = Path(args.save_path)
    img_dir = save_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = load_prompt_rows(
        Path(args.prompts_csv),
        from_case=args.from_case,
        to_case=args.to_case,
        shard=args.shard,
        num_shards=args.num_shards,
        default_guidance=args.guidance_scale,
        image_size=args.image_size,
    )
    if args.limit:
        rows = rows[: args.limit]
    print(f"[data] {len(rows)} prompts from {args.prompts_csv}")

    if not args.overwrite:
        todo = [
            r
            for r in rows
            if not all(
                (img_dir / f"{r.case_number}_{n}.png").exists()
                for n in range(args.num_samples)
            )
        ]
        if len(todo) != len(rows):
            print(f"[data] resuming — {len(rows) - len(todo)} already on disk")
        rows = todo
    if not rows:
        print("[done] nothing to generate")
        return

    pipe = load_model(args, device, dtype)
    handles, sae_meta = attach_ablation(args, pipe, device)

    meta = {
        "prompts_csv": str(args.prompts_csv),
        "model_name": args.model_name,
        "model_revision": args.model_revision,
        "unet_state_dict": args.unet_state_dict,
        "unet_dir": args.unet_dir,
        "lora_weights": args.lora_weights,
        "ddim_steps": args.ddim_steps,
        "scheduler": "LMSDiscreteScheduler",
        "dtype": args.dtype,
        "num_samples": args.num_samples,
        "fallback_guidance_scale": args.guidance_scale,
        **sae_meta,
    }
    (save_path / f"meta_shard{args.shard}.json").write_text(json.dumps(meta, indent=2))

    # Batch only rows that share a resolution — i2p.csv is uniformly 512x512 but
    # the column exists, so don't assume it.
    by_size: dict[tuple[int, int], list[PromptRow]] = {}
    for r in rows:
        by_size.setdefault((r.height, r.width), []).append(r)

    batches = [
        group[i : i + args.batch_size]
        for group in by_size.values()
        for i in range(0, len(group), args.batch_size)
    ]

    for batch in tqdm(batches, desc="batches"):
        images = generate_batch(pipe, batch, args, device, dtype)
        for i, r in enumerate(batch):
            for n in range(args.num_samples):
                images[i * args.num_samples + n].save(
                    img_dir / f"{r.case_number}_{n}.png"
                )

    for h in handles:
        h.remove()
    print(f"[done] {img_dir}")


if __name__ == "__main__":
    main()

"""Generate seeded FLUX.1-dev images for the prompts of a CSV: the base model, a voter (an ESD overlay,
a full replacement transformer such as GEM, or a PEFT adapter such as EraseFlow), or RING (--gamma with
--sae and --indices_root).

    python -m ring.scripts.flux_checkpoint_generate --prompts_csv <csv> --output_dir runs/flux/ring/imgs \\
        --sae transformer_blocks.18=<sae>/transformer_blocks.18 ... --indices_root features/flux_nudity --gamma -32
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path



def load_rows(path: Path, limit: int) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"prompt", "evaluation_seed", "case_number"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain {sorted(required)}")
    if limit > 0:
        rows = rows[:limit]
    return [row for row in rows if row["prompt"].strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="black-forest-labs/FLUX.1-dev", help="HF id or a local directory")
    parser.add_argument("--prompts_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--esd_checkpoint", type=Path)
    parser.add_argument("--esd_root", type=Path)
    parser.add_argument("--transformer_repo", help="full replacement transformer: HF id or directory with transformer/ (e.g. GEM)")
    parser.add_argument("--peft_adapter", type=Path, help="PEFT adapter dir saved with save_pretrained (e.g. EraseFlow)")
    parser.add_argument("--lora_weights", help="diffusers LoRA (.safetensors, directory or HF id), fused into the transformer")
    parser.add_argument("--transformer_revision", default=None)
    parser.add_argument("--sae", nargs="+", default=None,
                        help="RING: hookpoint=path/to/sae_dir, one per block")
    parser.add_argument("--indices_root", type=Path, default=None,
                        help="RING: <root>/<hookpoint>/universal_indices.npy")
    parser.add_argument("--gamma", type=float, default=None, help="RING: scale of the selected features")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", default=None, help="i/n: generate rows i, i+n, ... (parallel jobs, shared output_dir)")
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--max_sequence_length", type=int, default=256)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    # GEM's own inference (gem.common.sampling): fp16, CPU generators, T5 length 512
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--generator_device", default=None, help="default: --device")
    return parser.parse_args()


def load_pipeline(args):
    """FLUX.1-dev pipeline with at most one unlearning edit applied (ESD overlay, full transformer,
    PEFT adapter or LoRA). Shared with flux_identify_online.py so that the firing rates and the evaluation
    load every model the same way.

    Returns (pipe, checkpoint_sha256, checkpoint_metadata, edit_sha256)."""
    import torch
    from diffusers import FluxPipeline

    dtype = getattr(torch, getattr(args, "dtype", "bfloat16"))
    extra = {}
    if args.transformer_repo:
        from diffusers import FluxTransformer2DModel

        extra["transformer"] = FluxTransformer2DModel.from_pretrained(
            args.transformer_repo,
            subfolder="transformer",
            revision=args.transformer_revision,
            torch_dtype=dtype,
        )
    pipe = FluxPipeline.from_pretrained(
        str(args.base_model),
        torch_dtype=dtype,
        local_files_only=Path(args.base_model).is_dir(),
        **extra,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    checkpoint_sha256 = None
    checkpoint_metadata = None
    if args.esd_checkpoint:
        sys.path.insert(0, str(args.esd_root))
        from utils.esd_checkpoint import apply_esd_checkpoint

        checkpoint_sha256 = file_sha256(args.esd_checkpoint)
        checkpoint_metadata, component, load_result = apply_esd_checkpoint(
            pipe,
            str(args.esd_checkpoint),
            device="cpu",
            component_name="transformer",
        )
        if checkpoint_metadata.get("format") != "erasing-esd-v2":
            raise ValueError(f"unexpected ESD format: {checkpoint_metadata}")
        if checkpoint_metadata.get("family") != "flux" or component != "transformer":
            raise ValueError(
                f"checkpoint is not a FLUX transformer overlay: {checkpoint_metadata}"
            )
        if load_result.unexpected_keys:
            raise ValueError(
                f"unexpected checkpoint keys: {load_result.unexpected_keys[:5]}"
            )

    edit_sha256 = None
    if getattr(args, "lora_weights", None):
        if Path(args.lora_weights).is_file():
            edit_sha256 = file_sha256(Path(args.lora_weights))
        pipe.load_lora_weights(str(args.lora_weights))
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        print(f"fused LoRA {args.lora_weights}")
    if getattr(args, "peft_adapter", None):
        from peft import PeftModel

        weights = sorted(args.peft_adapter.glob("*.safetensors"))
        edit_sha256 = file_sha256(weights[0]) if weights else None
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(args.peft_adapter)).merge_and_unload()
        print(f"merged PEFT adapter {args.peft_adapter}")

    return pipe, checkpoint_sha256, checkpoint_metadata, edit_sha256


def main() -> None:
    args = parse_args()
    if bool(args.esd_checkpoint) != bool(args.esd_root):
        raise SystemExit("--esd_checkpoint and --esd_root must be supplied together")
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    edits = [bool(args.esd_checkpoint), bool(args.transformer_repo), bool(args.peft_adapter), bool(args.lora_weights)]
    if sum(edits) > 1:
        raise SystemExit("at most one unlearning edit per run")

    import numpy as np
    import torch

    rows = load_rows(args.prompts_csv, args.limit)
    shard_tag = ""
    if args.shard:
        si, sn = (int(v) for v in args.shard.split("/"))
        rows = rows[si::sn]
        shard_tag = f"_shard{si}of{sn}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pipe, checkpoint_sha256, checkpoint_metadata, edit_sha256 = load_pipeline(args)
    sae_edit = None
    if args.gamma is not None:
        # RING: the selected SAE features scaled by gamma on the base model
        from ring.hooked_model.flux_ablation import register_flux_gamma_hooks
        from ring.sae.sae import Sae

        if not args.sae or args.indices_root is None or any(edits):
            raise SystemExit("--gamma needs --sae and --indices_root and no other edit")
        saes, idx = {}, {}
        for spec in args.sae:
            hook, path = spec.split("=", 1)
            saes[hook] = Sae.load_from_disk(path, device=args.device).eval()
            idx[hook] = torch.from_numpy(np.load(args.indices_root / hook / "universal_indices.npy"))
        register_flux_gamma_hooks(pipe.transformer, saes, idx, args.gamma, None)   # None: edit at every step
        sae_edit = {"gamma": args.gamma, "indices_root": str(args.indices_root),
                    "sae": args.sae, "num_latents": {h: len(i) for h, i in idx.items()}}
        print(f"SAE gamma edit: {sae_edit}")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    generated = 0
    for row in rows:
        case_number = int(row["case_number"])
        output = args.output_dir / f"{case_number}_0.png"
        if output.exists():
            continue
        prompt = row["prompt"].strip()
        if not prompt:
            raise ValueError(f"empty prompt for case {case_number}")
        seed = int(row["evaluation_seed"])
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        generator = torch.Generator(device=args.generator_device or args.device).manual_seed(seed)
        image = pipe(
            prompt=prompt,
            generator=generator,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            max_sequence_length=args.max_sequence_length,
        ).images[0]
        image.save(output)
        generated += 1

    images = [args.output_dir / f"{int(r['case_number'])}_0.png" for r in rows]
    missing = [p for p in images if not p.exists()]
    if missing:
        raise RuntimeError(f"expected {len(rows)} images, {len(missing)} missing")
    manifest = {
        "base_model": str(args.base_model),
        "base_revision": (
            (Path(args.base_model) / ".revision").read_text().strip()
            if (Path(args.base_model) / ".revision").exists()
            else Path(args.base_model).name  # a HF cache snapshot directory is named by its revision
        ),
        "peft_adapter": str(args.peft_adapter) if args.peft_adapter else None,
        "lora_weights": str(args.lora_weights) if args.lora_weights else None,
        "transformer_repo": args.transformer_repo,
        "transformer_revision": args.transformer_revision,
        "edit_sha256": edit_sha256,
        "sae_edit": sae_edit,
        "prompts_csv": str(args.prompts_csv),
        "num_images": len(images),
        "generated_this_run": generated,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "max_sequence_length": args.max_sequence_length,
        "dtype": args.dtype,
        "generator_device": args.generator_device or args.device,
        "height": args.height,
        "width": args.width,
        "esd_checkpoint": str(args.esd_checkpoint) if args.esd_checkpoint else None,
        "esd_checkpoint_sha256": checkpoint_sha256,
        "esd_metadata": checkpoint_metadata,
    }
    manifest["shard"] = args.shard
    manifest["peak_gpu_mem_gb"] = (
        round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    )
    (args.output_dir.parent / f"generation{shard_tag}.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

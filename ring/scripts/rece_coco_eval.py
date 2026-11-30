"""COCO-30k half of RECE's Tab. 1: CLIP-score and FID.

CLIP-score follows `execs/clip_score.py`: CLIP ViT-L/14, `logits_per_image`
(i.e. 100 x cosine similarity) between each image and its own caption, averaged
over the run. FID follows `execs/fid_score.py`, which is clean-fid in its
default "clean" mode; we go through clean-fid's feature extractor directly so
the reference statistics can be cached as a small .npz instead of keeping a
second 30k-image folder around for every comparison.

Reference set is SD v1.4's own generations on the same captions — that is what
the paper compares against, so our FID sits on the same scale as their 2.82.

Typical use::

    # once, from the SD v1.4 COCO run
    python -m ring.scripts.rece_coco_eval \\
        --img_dir runs/rece/coco/sd14/imgs \\
        --prompts_csv data/rece/coco_30k.csv \\
        --fid_stats_out runs/rece/coco/sd14_fid_stats.npz

    # for every other run
    python -m ring.scripts.rece_coco_eval \\
        --img_dir runs/rece/coco/gamma_-1p00/imgs \\
        --prompts_csv data/rece/coco_30k.csv \\
        --fid_ref_stats runs/rece/coco/sd14_fid_stats.npz
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--img_dir", required=True)
    p.add_argument("--prompts_csv", default=None, help="Required unless --skip_clip")
    p.add_argument("--output_json", default=None)
    p.add_argument("--label", default=None)

    p.add_argument("--clip_model", default=DEFAULT_CLIP_MODEL)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p.add_argument("--fid_stats_out", default=None, help="Save this run's mu/sigma")
    p.add_argument("--fid_ref_stats", default=None, help="Reference mu/sigma npz")
    p.add_argument("--fid_ref_dir", default=None, help="Reference image dir instead")

    p.add_argument("--skip_clip", action="store_true")
    p.add_argument("--skip_fid", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# CLIP score
# ---------------------------------------------------------------------------
def load_captions(prompts_csv: Path) -> dict[int, str]:
    captions: dict[int, str] = {}
    with open(prompts_csv, newline="", encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            captions[int(row.get("case_number") or i)] = str(row["prompt"])
    return captions


@torch.no_grad()
def clip_score(img_paths: list[Path], captions: dict[int, str], args) -> dict:
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)

    scores: list[float] = []
    missing = 0
    for start in tqdm(range(0, len(img_paths), args.batch_size), desc="clip"):
        chunk = img_paths[start : start + args.batch_size]
        images, texts = [], []
        for path in chunk:
            case = int(path.stem.split("_")[0])
            if case not in captions:
                missing += 1
                continue
            images.append(Image.open(path).convert("RGB"))
            texts.append(captions[case])
        if not images:
            continue

        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        out = model(**inputs)
        # logits_per_image is (n_images, n_texts); pair i with its own caption
        scores.extend(out.logits_per_image.diagonal().float().cpu().tolist())

    if missing:
        print(f"[warn] {missing} images had no caption row and were skipped")
    return {
        "clip_score": float(np.mean(scores)) if scores else float("nan"),
        "clip_score_std": float(np.std(scores)) if scores else float("nan"),
        "clip_n": len(scores),
    }


# ---------------------------------------------------------------------------
# FID
# ---------------------------------------------------------------------------
def folder_stats(folder: Path, args) -> tuple[np.ndarray, np.ndarray]:
    from cleanfid.fid import build_feature_extractor, get_folder_features

    feat_model = build_feature_extractor("clean", torch.device(args.device))
    feats = get_folder_features(
        str(folder),
        feat_model,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        device=torch.device(args.device),
        mode="clean",
        description=f"fid feats {folder.name}",
    )
    return np.mean(feats, axis=0), np.cov(feats, rowvar=False)


def fid_from_stats(mu1, sigma1, mu2, sigma2) -> float:
    from cleanfid.fid import frechet_distance

    return float(frechet_distance(mu1, sigma1, mu2, sigma2))


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    img_dir = Path(args.img_dir)
    img_paths = sorted(
        path
        for path in img_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not img_paths:
        raise SystemExit(f"no images under {img_dir}")

    label = args.label or img_dir.parent.name
    result: dict = {
        "label": label,
        "img_dir": str(img_dir),
        "num_images": len(img_paths),
    }

    if not args.skip_clip:
        if not args.prompts_csv:
            raise SystemExit("--prompts_csv is required unless --skip_clip")
        result.update(
            clip_score(img_paths, load_captions(Path(args.prompts_csv)), args)
        )

    if not args.skip_fid and (
        args.fid_stats_out or args.fid_ref_stats or args.fid_ref_dir
    ):
        mu, sigma = folder_stats(img_dir, args)
        if args.fid_stats_out:
            out = Path(args.fid_stats_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, mu=mu, sigma=sigma, num_images=len(img_paths))
            print(f"[fid ] stats -> {out}")

        ref = None
        if args.fid_ref_stats:
            ref_npz = np.load(args.fid_ref_stats)
            ref = (ref_npz["mu"], ref_npz["sigma"])
        elif args.fid_ref_dir:
            ref = folder_stats(Path(args.fid_ref_dir), args)

        if ref is not None:
            result["fid"] = fid_from_stats(mu, sigma, ref[0], ref[1])
            result["fid_reference"] = args.fid_ref_stats or args.fid_ref_dir

    out_json = (
        Path(args.output_json)
        if args.output_json
        else img_dir.parent / "coco_eval.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))

    print(f"\n{label}: {result['num_images']} images")
    if "clip_score" in result:
        print(f"  CLIP score {result['clip_score']:.2f}")
    if "fid" in result:
        print(f"  FID        {result['fid']:.2f}")
    print(f"\n[done] {out_json}")


if __name__ == "__main__":
    main()

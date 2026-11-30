"""pytorch-fid between image sets and candidate references, to find which reference reproduces
TRCE's Table 1 COCO numbers (their coco-sd14-gt.npz and real-image reference are not released).

--set NAME=PATH (repeated): a directory of images or a .tar of one (extracted to a temp dir).
--ref NAME=PATH (repeated): a directory, a .tar, or an existing .npz with mu/sigma. Directory/tar
references are cached as <cache_dir>/<NAME>.npz. A reference directory can be restricted to the
COCO ids of a prompt CSV with --ref_ids NAME=CSV (files *_<id:012d>.jpg, e.g. val2014).
Images are loaded as trce_coco_eval.py does (load_512: centre-crop + resize 512 when not 512 px).
Writes --out_json {set: {ref: fid}} and prints a table.
"""

import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np

import ring.scripts.trce_coco_eval as tce  # noqa: E402
from ring.scripts.trce_coco_eval import fid, inception_stats  # noqa: E402
from PIL import Image  # noqa: E402

CROP_512 = tce.load_512


def squash_512(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC)

EXT = {".jpg", ".jpeg", ".png"}


def files_of(path: Path, tmp: Path) -> list[Path]:
    if path.suffix == ".tar":
        d = tmp / path.stem
        with tarfile.open(path) as t:
            t.extractall(d)
        path = d
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in EXT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", nargs="+", required=True)
    p.add_argument("--ref", nargs="+", required=True)
    p.add_argument("--ref_ids", nargs="*", default=[])
    p.add_argument("--ref_cases", nargs="*", default=[], help="NAME=CSV: keep files <case_number>_*.jpg of the CSV")
    p.add_argument("--squash", nargs="*", default=[], help="refs loaded by resizing to 512x512 without cropping")
    p.add_argument("--cache_dir", type=Path, required=True)
    p.add_argument("--out_json", type=Path, required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    ids = {}
    for spec in a.ref_ids:
        n, c = spec.split("=", 1)
        ids[n] = {int(r["coco_id"]) for r in csv.DictReader(open(c, encoding="utf-8"))}
    cases = {}
    for spec in a.ref_cases:
        n, c = spec.split("=", 1)
        cases[n] = {r["case_number"] for r in csv.DictReader(open(c, encoding="utf-8"))}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        refs = {}
        for spec in a.ref:
            n, path = spec.split("=", 1)
            path, cache = Path(path), a.cache_dir / f"{n}.npz"
            if path.suffix == ".npz":
                cache = path
            if not cache.exists():
                fs = files_of(path, tmp)
                if n in ids:
                    fs = [f for f in fs if int(f.stem.split("_")[-1]) in ids[n]]
                if n in cases:
                    fs = [f for f in fs if f.stem.split("_")[0] in cases[n]]
                tce.load_512 = squash_512 if n in a.squash else CROP_512
                mu, sigma = inception_stats(fs, a)
                tce.load_512 = CROP_512
                np.savez(cache, mu=mu, sigma=sigma, n=len(fs))
                print(f"ref {n}: {len(fs)} images -> {cache}", flush=True)
            z = np.load(cache)
            refs[n] = (z["mu"], z["sigma"])
        out = {}
        for spec in a.set:
            n, path = spec.split("=", 1)
            fs = files_of(Path(path), tmp)
            mu, sigma = inception_stats(fs, a)
            out[n] = {"n": len(fs), **{r: fid(mu, sigma, *refs[r]) for r in refs}}
            print(n, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out[n].items()}), flush=True)
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

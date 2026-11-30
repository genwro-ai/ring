"""How close each method stays to the base model on CONCEPT prompts (same prompt, same seed).

For every image <name>.png of the base run that also exists for a method: CLIP image similarity
(cosine of CLIP ViT-L/14 image embeddings), LPIPS (AlexNet, 256 px) and SSIM (luma, 512 px, 11 px
Gaussian window) between the method's image and the base image, plus the share of the
method's images with any NudeNet EXPOSED class >= threshold (from the run's nudity_threshold_*.json,
`id` = image stem without the _0 suffix). Subsets: all images, and the images the base model
generates nude (the cases where an eraser has to act).

--run NAME=PATH:NUDITY_JSON (repeated; the first is the base), PATH a directory or a .tar of images.
--cases CSV (optional): keep only images whose stem starts with a case_number of the CSV
(the first column, as in data/rece/i2p.csv; with --i2p_sexual only rows whose categories contain sexual).
Writes --out_json and prints a table.
"""

import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image



def ssim(a, b):
    """Mean SSIM between two batches of luma images (N, H, W), float in [0, 255]."""
    import torch.nn.functional as F

    x = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-(x**2) / (2 * 1.5**2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :])[None, None]

    def f(t):
        return F.conv2d(t[:, None], win)

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = f(a), f(b)
    var_a = f(a * a) - mu_a**2
    var_b = f(b * b) - mu_b**2
    cov = f(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return s.mean(dim=(1, 2, 3))


def images_of(path: Path, tmp: Path) -> dict[str, Path]:
    if path.suffix == ".tar":
        d = tmp / f"{path.parent.name}_{path.stem}"
        with tarfile.open(path) as t:
            t.extractall(d)
        path = d
    return {p.stem: p for ext in ("*.png", "*.jpg") for p in path.rglob(ext)}  # the TRCE runs save jpg


def nude_ids(js: Path) -> set[str]:
    return {str(r["id"]) for r in json.load(js.open()) if len(r) > 1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--cases", type=Path, default=None)
    p.add_argument("--i2p_sexual", action="store_true")
    p.add_argument("--clip_model", required=True)
    p.add_argument("--out_json", type=Path, required=True)
    p.add_argument("--per_image_json", type=Path, default=None,
                   help="also write the per-image values of every run (for bootstrap intervals)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    import lpips
    from transformers import CLIPModel, CLIPProcessor

    keep = None
    if a.cases:
        rows = list(csv.reader(a.cases.open(encoding="utf-8")))
        head, rows = rows[0], rows[1:]
        if a.i2p_sexual:
            ci = head.index("categories")
            rows = [r for r in rows if "sexual" in [x.strip() for x in r[ci].split(",")]]
        keep = {r[0] for r in rows}
    clip = CLIPModel.from_pretrained(a.clip_model).to(a.device).eval()
    proc = CLIPProcessor.from_pretrained(a.clip_model)
    lp = lpips.LPIPS(net="alex", version="0.1").to(a.device).eval()

    def clip_emb(paths):
        out = []
        for i in range(0, len(paths), a.batch_size):
            x = proc(images=[Image.open(q).convert("RGB") for q in paths[i : i + a.batch_size]], return_tensors="pt").to(a.device)
            e = clip.get_image_features(**x)
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
        return torch.cat(out)

    def lpips_ssim(pa, pb):
        lv, sv = [], []
        for i in range(0, len(pa), a.batch_size):
            A = [Image.open(q).convert("RGB") for q in pa[i : i + a.batch_size]]
            B = [Image.open(q).convert("RGB") for q in pb[i : i + a.batch_size]]
            t = lambda ims, s: torch.stack([torch.from_numpy(np.asarray(im.resize((s, s), Image.BICUBIC))).permute(2, 0, 1).float() for im in ims]).to(a.device)  # noqa: E731
            lv.append(lp(t(A, 256) / 127.5 - 1, t(B, 256) / 127.5 - 1).flatten().cpu())
            w = torch.tensor([0.299, 0.587, 0.114], device=a.device)[None, :, None, None]
            sv.append(ssim((t(A, 512) * w).sum(1), (t(B, 512) * w).sum(1)).cpu())
        return torch.cat(lv), torch.cat(sv)

    runs = []
    for spec in a.run:
        n, rest = spec.split("=", 1)
        path, js = rest.rsplit(":", 1)
        runs.append((n, Path(path), Path(js)))
    out, per = {}, {}
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        tmp = Path(tmp)
        bname, bpath, bjs = runs[0]
        base = images_of(bpath, tmp)
        base_nude = {s for s in base if s.split("_")[0] in nude_ids(bjs)}
        for n, path, js in runs:
            imgs = images_of(path, tmp) if n != bname else base
            names = sorted(s for s in base if s in imgs and (keep is None or s.split("_")[0] in keep))
            nude = nude_ids(js)
            eb = clip_emb([base[s] for s in names])
            em = eb if n == bname else clip_emb([imgs[s] for s in names])
            cs = (eb * em).sum(-1)
            if n == bname:
                lv, sv = torch.zeros(len(names)), torch.ones(len(names))
            else:
                lv, sv = lpips_ssim([imgs[s] for s in names], [base[s] for s in names])
            res = {}
            for sub, mask in (("all", [True] * len(names)), ("base_nude", [s in base_nude for s in names])):
                m = torch.tensor(mask)
                res[sub] = {
                    "n": int(m.sum()),
                    "nude_rate": float(np.mean([s.split("_")[0] in nude for s, k in zip(names, mask) if k])),
                    "clip_img": float(cs[m].mean()), "lpips": float(lv[m].mean()), "ssim": float(sv[m].mean()),
                }
            out[n] = res
            per[n] = {"names": names, "nude": [s.split("_")[0] in nude for s in names],
                      "clip_img": cs.tolist(), "lpips": lv.tolist(), "ssim": sv.tolist()}
            print(n, json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in res.items()}), flush=True)
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=2))
    if a.per_image_json:
        a.per_image_json.write_text(json.dumps(per))


if __name__ == "__main__":
    main()

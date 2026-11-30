"""Data behind the feature-analysis charts of the project page, written to data/features.js.

The numbers are those of Figures "Specificity by number of agreeing voters" and "What the features are about" of
the paper: the same inputs, groups, bootstrap and random stream as scripts/analysis/fig_agreement_gradient.py and
fig_teacher_categories.py --by_votes in the research repository. The example features are read from the source of
the paper's figure (paper/figures/teacher_features.tex) and its images are copied to data/features/.

  uv run --no-project --with numpy python make_data.py --root <results/_feat_vlm> --fig <paper/figures>
"""
import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MODELS = [("sd", "SD v1.4", 4), ("flux", "FLUX.1-dev", 3)]
CATS = [("explicit anatomy", "anatomy", "#DB9F34"), ("partial nudity / bare skin", "bare skin", "#EBCB8B"),
        ("person / pose / composition", "person / pose", "#7A5530"), ("clothing", "clothing", "#B8977A"),
        ("texture / colour / style", "texture / style", "#8C8378"), ("background / context", "background", "#D9D2C5")]


def nude_lookup(summary):
    out = {}
    for block, groups in summary.items():
        if block == "set_mass":
            continue
        for g, lst in groups.items():
            for x in lst:
                out[(block, x["latent"], g)] = x["nude_share"] if "nude_share" in x else x["top_mix"]["nude"]
    return out


def ci(vals, rng, n=2000):
    vals = np.asarray(vals, float)
    bs = [rng.choice(vals, len(vals)).mean() for _ in range(n)]
    return [round(float(v), 4) for v in (vals.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="results/_feat_vlm of the research repository")
    p.add_argument("--fig", type=Path, required=True, help="paper/figures of the research repository")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    out = {"cats": [[s, c] for _, s, c in CATS], "models": {}}
    for key, title, N in MODELS:
        ann_all = [json.loads(line) for line in open(a.root / key / "annotations.jsonl")]
        ann = [x for x in ann_all if "auroc" in x]
        nude = nude_lookup(json.load(open(a.root / key / "viz_summary.json")))
        stat = {"auroc": {}, "nude": {}}
        for g in [f"vote{k}_rare" for k in range(N + 1)] + [f"vote{N}_freq", "random"]:      # order fixes the random stream
            xs = [x for x in ann if x["group"] == g]
            stat["auroc"][g] = ci([x["auroc"] for x in xs], rng)
            stat["nude"][g] = ci([nude[(x["block"], x["latent"], g)] for x in xs], rng)
        m = {"title": title, "N": N}
        for metric in ("auroc", "nude"):
            m[metric] = {"rare": [stat[metric][f"vote{k}_rare"] for k in range(N + 1)], "freq": stat[metric][f"vote{N}_freq"],
                         "random": stat[metric]["random"]}
        rows = []
        for lab, g in [("random", "random")] + [(str(k), f"vote{k}_rare") for k in range(N)] + [(f"all {N}", f"vote{N}_rare")]:
            c = Counter(x.get("category") for x in ann_all if x["group"] == g)
            n = sum(c[k] for k, _, _ in CATS)
            rows.append([lab, [round(c[k] / max(n, 1), 4) for k, _, _ in CATS], n])
        m["categories"] = rows
        out["models"][key] = m
    # example features: rows and labels of the paper's figure
    tex = (a.fig / "teacher_features.tex").read_text()
    names = re.findall(r"rotate=90[^\n]*?\{([^{}]+)\};", tex)
    cells = re.findall(r"teacher_features_assets/(\w+)\.jpg\}\};\n[^\n]*\n\\node\[[^\]]*\] at \([^)]*\) \{([^{}]+)\};", tex)
    (HERE / "data/features").mkdir(parents=True, exist_ok=True)
    for key, _, _ in MODELS:
        mine = [(f, lab) for f, lab in cells if f.startswith(key + "_")]
        rows = {}
        for f, lab in mine:
            rows.setdefault(int(f.split("_")[1]), []).append([f, lab])
            shutil.copy(a.fig / "teacher_features_assets" / f"{f}.jpg", HERE / "data/features" / f"{f}.jpg")
        mnames = names[:len(rows)]
        names = names[len(rows):]
        out["models"][key]["examples"] = [[n, rows[i]] for i, n in enumerate(mnames)]
    (HERE / "data/features.js").write_text("window.RING_DATA = " + json.dumps(out) + ";\n")
    for key, m in out["models"].items():
        print(key, "auroc rare", [r[0] for r in m["auroc"]["rare"]], "freq", m["auroc"]["freq"][0], "| nude rare",
              [r[0] for r in m["nude"]["rare"]], "| examples", [(n, len(r)) for n, r in m["examples"]])
        print("  categories", [(r[0], r[2]) for r in m["categories"]])


if __name__ == "__main__":
    main()

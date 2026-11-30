"""
Feature selection of RING, from the firing rates of the base model and of the voters (flux_identify_online.py
or sd_identify_online.py). Per block, with f the firing frequency of a feature (the fraction of tokens x
steps where it is active):

    sup(i, m)  = f_base(i, concept) lies above the 10% quantile of the block          (--active_quantile)
                 and (f_base(i, concept) - f_m(i, concept)) / f_base(i, concept) > lambda   (--lam, 0.5)
    selected   = { i : sup(i, m) for every voter m }
                 and f_base(i, generic) lies within the lowest 2% of the block       (--rarity, 0.02)

A voter whose SAE reconstruction error (FVU) exceeds --max_fvu_ratio x that of the base model on any block
is refused: the SAE would be out of distribution on that model.

Writes <out_dir>/<block>/universal_indices.npy (the selected features), <out_dir>/<block>/votes.npy (the
number of voters that suppress each feature) and <out_dir>/identify_summary.json.

    python -m ring.scripts.select_features --base rates/base --voter esd=rates/esd gem=rates/gem \\
        eraseflow=rates/eraseflow --out_dir features/flux_nudity
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def select(base_rates, voter_rates: dict, block: str, lam=0.5, active_quantile=0.10, rarity=0.02, min_votes=None):
    """The rule above for one block. Returns (selected mask, votes per feature, per-voter masks, thresholds)."""
    base_c = base_rates[f"{block}__anchor_freq"]
    base_g = base_rates[f"{block}__neutral_freq"]
    theta = float(np.quantile(base_c, active_quantile))
    active = base_c > theta
    sup = {m: active & ((base_c - r[f"{block}__anchor_freq"]) / np.maximum(base_c, 1e-12) > lam)
           for m, r in voter_rates.items()}
    votes = np.sum(list(sup.values()), axis=0)
    selected = votes >= (min_votes or len(voter_rates))
    cap = None
    if rarity is not None:
        cap = float(np.quantile(base_g, rarity))
        selected &= base_g <= cap
    return selected, votes, sup, {"active_threshold": theta, "rarity_cap": cap}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True, help="firing-rate directory of the base model")
    p.add_argument("--voter", nargs="+", required=True, help="name=firing-rate directory of each unlearned model")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--lam", type=float, default=0.5, help="relative drop of the firing frequency that counts as suppression")
    p.add_argument("--active_quantile", type=float, default=0.10,
                   help="a feature must fire on concept prompts more often than this quantile of the block")
    p.add_argument("--rarity", type=float, default=0.02,
                   help="keep the features within this lowest share of generic firing frequencies (none: off)",)
    p.add_argument("--min_votes", type=int, default=None, help="default: all voters (the paper). Lower values are ablations")
    p.add_argument("--max_fvu_ratio", type=float, default=1.5)
    return p.parse_args()


def main():
    args = parse_args()
    base_rates = np.load(args.base / "firing_rates.npz")
    base_stats = json.loads((args.base / "identify_stats.json").read_text())
    blocks = list(base_stats["fvu_normalized"])
    voters = dict(spec.split("=", 1) for spec in args.voter)

    summary = {"lam": args.lam, "active_quantile": args.active_quantile, "rarity": args.rarity,
               "min_votes": args.min_votes, "base_fvu": base_stats["fvu_normalized"], "voters": {}, "blocks": {}}
    rates, ood = {}, []
    for name, d in voters.items():
        st = json.loads((Path(d) / "identify_stats.json").read_text())
        ratio = {b: st["fvu_normalized"][b] / base_stats["fvu_normalized"][b] for b in blocks}
        summary["voters"][name] = {"dir": d, "fvu": st["fvu_normalized"], "fvu_ratio_to_base": ratio}
        if max(ratio.values()) > args.max_fvu_ratio:
            ood.append(name)
        rates[name] = np.load(Path(d) / "firing_rates.npz")
    if ood:
        raise SystemExit(f"SAE out of distribution (FVU > {args.max_fvu_ratio}x base) for {ood}; "
                         f"see {json.dumps(summary['voters'], indent=1)}")

    for b in blocks:
        selected, votes, sup, thr = select(base_rates, rates, b, args.lam, args.active_quantile, args.rarity, args.min_votes)
        out = args.out_dir / b
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "universal_indices.npy", np.where(selected)[0].astype(np.int64))
        np.save(out / "votes.npy", votes.astype(np.int8))
        summary["blocks"][b] = {
            "num_latents": int(votes.size),
            **thr,
            "suppressed_per_voter": {m: int(s.sum()) for m, s in sup.items()},
            "selected": int(selected.sum()),
            "at_least": {f"{k}_of_{len(voters)}": int((votes >= k).sum()) for k in range(1, len(voters) + 1)},
            "leave_one_out": {f"without_{m}": int(np.all([sup[o] for o in voters if o != m], axis=0).sum()) for m in voters},
            "pairwise": {f"{a}&{c}": int((sup[a] & sup[c]).sum()) for a, c in itertools.combinations(voters, 2)},
        }
    (args.out_dir / "identify_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({b: v["selected"] for b, v in summary["blocks"].items()}, indent=2))


if __name__ == "__main__":
    main()

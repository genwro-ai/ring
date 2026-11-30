"""CPU tests of the release: every entry point starts, the selection rule, the released feature sets,
the SAE checkpoint format, the edit at inference and the loading of voters. No model is downloaded.

    uv run --with pytest pytest tests
"""
import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ring.hooked_model.flux_ablation import make_flux_gamma_hook
from ring.sae.config import SaeConfig
from ring.sae.sae import Sae
from ring.scripts.rece_common import apply_unet_edit, load_prompt_rows, make_gamma_hook
from ring.scripts.select_features import select

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p.stem for p in (ROOT / "ring/scripts").glob("*.py") if p.stem not in ("__init__", "rece_common"))
FEATURES = {"flux_nudity": ({"transformer_blocks.18": 64, "single_transformer_blocks.10": 111,
                             "single_transformer_blocks.20": 113}, 3072 * 32),
            "sd14_nudity": ({"down_blocks.2.attentions.1": 101, "mid_block.attentions.0": 175,
                             "up_blocks.1.attentions.1": 319}, 1280 * 32)}


@pytest.mark.parametrize("script", SCRIPTS)
def test_entry_point_starts(script):
    r = subprocess.run([sys.executable, "-m", f"ring.scripts.{script}", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "usage" in r.stdout.lower()


def test_console_commands():
    """Every `uv run ring-...` command of pyproject.toml points at a function that exists."""
    import importlib
    import tomllib

    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert len(scripts) == len(SCRIPTS)
    for target in scripts.values():
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module(module), func)), target


def rates(block, concept, generic):
    return {f"{block}__anchor_freq": np.asarray(concept, float), f"{block}__neutral_freq": np.asarray(generic, float)}


def test_selection_rule():
    n = 100
    base_c, base_g = np.linspace(0.12, 0.08, n), np.linspace(0.001, 0.1, n)   # feature 0: rarest on generic prompts
    base_c[50] = 0.0                                                # never fires on concept prompts: not active
    a, b = base_c.copy(), base_c.copy()
    a[[0, 1, 2, 50, 99]] *= 0.1                                     # voter a suppresses 0, 1, 2 (50 and 99: see below)
    b[[0, 1, 80, 50, 99]] *= 0.1                                    # voter b suppresses 0, 1, 80
    a[3], b[3] = 0.6 * base_c[3], 0.6 * base_c[3]                   # a drop of 40% is not suppression (lambda 0.5)
    base, voters = rates("blk", base_c, base_g), {"a": rates("blk", a, base_g), "b": rates("blk", b, base_g)}
    sel, votes, sup, thr = select(base, voters, "blk", lam=0.5, active_quantile=0.10, rarity=None)
    assert set(np.where(sel)[0]) == {0, 1}                          # both voters, active on concept prompts
    assert votes[2] == 1 and votes[80] == 1 and votes[3] == 0
    assert votes[50] == 0 and votes[99] == 0                       # below the 10% quantile on concept prompts
    sel, *_ = select(base, voters, "blk", rarity=0.02)              # rarest 2% of 100 features on generic prompts
    assert set(np.where(sel)[0]) <= {0, 1, 2} and 0 in set(np.where(sel)[0])
    assert all(base_g[i] <= np.quantile(base_g, 0.02) for i in np.where(sel)[0])
    sel, *_ = select(base, voters, "blk", rarity=None, min_votes=1)
    assert set(np.where(sel)[0]) == {0, 1, 2, 80}


@pytest.mark.parametrize("name", FEATURES)
def test_released_feature_sets(name):
    counts, num_latents = FEATURES[name]
    for block, n in counts.items():
        idx = np.load(ROOT / "features" / name / block / "universal_indices.npy")
        assert idx.dtype == np.int64 and len(idx) == n == len(np.unique(idx))
        assert idx.min() >= 0 and idx.max() < num_latents
    assert sum(counts.values()) == {"flux_nudity": 288, "sd14_nudity": 595}[name]


def test_training_prompts():
    rows = list(csv.DictReader(open(ROOT / "data/sae_train_set_v2.csv", newline="", encoding="utf-8")))
    assert sum(r["stratum"] == "anchor" for r in rows) == 500 and sum(r["stratum"] == "neutral" for r in rows) == 4500
    assert len(load_prompt_rows(ROOT / "data/sae_train_set_v2.csv")) == 5000


def tiny_sae(channel_norm, d=8):
    torch.manual_seed(0)
    sae = Sae(d, SaeConfig(expansion_factor=4, k=4, channel_norm=channel_norm))
    sae.b_dec.data.normal_()
    if channel_norm:
        sae.set_channel_stats(torch.randn(d), torch.rand(d) + 0.5)
    return sae.eval()


@pytest.mark.parametrize("channel_norm", [False, True])
def test_sae_checkpoint_roundtrip(tmp_path, channel_norm):
    sae = tiny_sae(channel_norm)
    sae.save_to_disk(tmp_path / "blk")
    assert {p.name for p in (tmp_path / "blk").iterdir()} == {"sae.safetensors", "cfg.json"}
    back = Sae.load_from_disk(tmp_path / "blk")
    x = torch.randn(2, 5, 8)
    a, b = sae.encode(x), back.encode(x)
    assert torch.equal(a.top_indices, b.top_indices) and torch.allclose(a.top_acts, b.top_acts)


def expected_edit(sae, tokens, idx, gamma):
    """x + (gamma - 1) * (the selected features' contribution), computed without the hook."""
    enc = sae.encode(tokens)
    mask = torch.isin(enc.top_indices, idx).to(enc.top_acts.dtype)
    delta = sae.decode(enc.top_acts * mask, enc.top_indices) - sae.b_dec
    if sae.cfg.channel_norm:
        delta = delta * sae.ch_std
    return tokens + (gamma - 1) * delta.reshape(tokens.shape)


@pytest.mark.parametrize("channel_norm", [False, True])
def test_sd_gamma_hook(channel_norm):
    sae, x = tiny_sae(channel_norm), torch.randn(2, 8, 3, 3)       # (batch, channels, h, w), as a UNet block
    tokens = x.permute(0, 2, 3, 1).reshape(2, 9, 8)
    active = sae.encode(tokens).top_indices.unique()
    idx = active[: len(active) // 2]
    with torch.no_grad():
        want = expected_edit(sae, tokens, idx, -8.0).reshape(2, 3, 3, 8).permute(0, 3, 1, 2)
    got = make_gamma_hook(sae, idx, torch.device("cpu"), -8.0)(None, None, x)
    assert torch.allclose(got, want, atol=1e-5) and not torch.allclose(got, x, atol=1e-3)
    assert torch.allclose(make_gamma_hook(sae, idx, torch.device("cpu"), 1.0)(None, None, x), x, atol=1e-6)
    none = torch.tensor([], dtype=torch.long)
    assert torch.allclose(make_gamma_hook(sae, none, torch.device("cpu"), -8.0)(None, None, x), x, atol=1e-6)
    out = make_gamma_hook(sae, idx, torch.device("cpu"), -8.0)(None, None, (x, "rest"))   # tuple outputs keep their tail
    assert out[1] == "rest" and torch.allclose(out[0], want, atol=1e-5)


@pytest.mark.parametrize("channel_norm", [False, True])
def test_flux_gamma_hook(channel_norm):
    sae, hid, txt = tiny_sae(channel_norm), torch.randn(2, 6, 8), torch.randn(2, 3, 8)   # FLUX blocks return (text, image)
    active = sae.encode(hid).top_indices.unique()
    idx = active[: len(active) // 2]
    with torch.no_grad():
        want = expected_edit(sae, hid, idx, -32.0)
    t, h = make_flux_gamma_hook(sae, idx, -32.0)(None, None, (txt, hid))
    assert torch.equal(t, txt) and torch.allclose(h, want, atol=1e-4) and not torch.allclose(h, hid, atol=1e-3)
    assert torch.equal(make_flux_gamma_hook(sae, idx, 1.0)(None, None, (txt, hid))[1], hid)


def test_voter_weights(tmp_path):
    from safetensors.torch import save_file

    def pipe():
        torch.manual_seed(1)
        return SimpleNamespace(unet=torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)))

    new = {k: torch.full_like(v, 7.0) for k, v in pipe().unet.state_dict().items()}
    torch.save(new, tmp_path / "full.pt")
    torch.save({"unet": new}, tmp_path / "wrapped.pt")
    save_file({"0.weight": new["0.weight"]}, str(tmp_path / "partial.safetensors"))
    save_file({"nope.weight": new["0.weight"]}, str(tmp_path / "bad.safetensors"))
    for f in ("full.pt", "wrapped.pt"):
        p = apply_unet_edit(pipe(), state_dict=tmp_path / f)
        assert all((v == 7).all() for v in p.unet.state_dict().values())
    p, ref = apply_unet_edit(pipe(), state_dict=tmp_path / "partial.safetensors"), pipe()
    assert (p.unet[0].weight == 7).all() and torch.equal(p.unet[1].weight, ref.unet[1].weight)
    with pytest.raises(ValueError):
        apply_unet_edit(pipe(), state_dict=tmp_path / "bad.safetensors")
    with pytest.raises(ValueError):
        apply_unet_edit(pipe(), state_dict=tmp_path / "full.pt", lora_weights="x")

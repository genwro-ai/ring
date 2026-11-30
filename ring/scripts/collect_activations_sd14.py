"""
Collect activations from Stable Diffusion 1.4 (or a variant with custom UNet weights)
for a given hookpoint and save them to a file.
"""

import os
import sys

from simple_parsing import parse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
from accelerate import Accelerator
from diffusers import DiffusionPipeline, UNet2DConditionModel

import ring.hooked_model.scheduler
from ring.hooked_model.hooked_model import HookedDiffusionModel
from ring.hooked_model.utils import get_timesteps
from ring.sae.cache_activations_runner import CacheActivationsRunner
from ring.sae.config import CacheActivationsRunnerConfig


def run():
    args = parse(CacheActivationsRunnerConfig)
    accelerator = Accelerator()

    pipe = DiffusionPipeline.from_pretrained(
        args.model_name,
        revision=os.environ.get("MODEL_REVISION"),
        torch_dtype=args.torch_dtype,
    ).to(accelerator.device)

    # Load custom UNet weights if provided via environment variable.
    # CUSTOM_UNET_PATH: raw state_dict .pt file (e.g. ESD).
    # CUSTOM_UNET_REPO: HF repo id or local diffusers-format dir with a `unet/` subfolder (e.g. MACE).
    custom_unet_path = os.environ.get("CUSTOM_UNET_PATH")
    custom_unet_repo = os.environ.get("CUSTOM_UNET_REPO")
    if custom_unet_path:
        print(f"Loading custom UNet state_dict from: {custom_unet_path}")
        pipe.unet.load_state_dict(
            torch.load(custom_unet_path, map_location=accelerator.device)
        )
    elif custom_unet_repo:
        subfolder = os.environ.get("CUSTOM_UNET_SUBFOLDER", "unet")
        print(f"Loading custom UNet from: {custom_unet_repo} (subfolder={subfolder})")
        pipe.unet = UNet2DConditionModel.from_pretrained(
            custom_unet_repo,
            subfolder=subfolder,
            torch_dtype=args.torch_dtype,
        ).to(accelerator.device)

    model = pipe.unet
    scheduler = ring.hooked_model.scheduler.DDIMScheduler.from_config(
        pipe.scheduler.config
    )
    hooked_model = HookedDiffusionModel(
        model=model,
        scheduler=scheduler,
        encode_prompt=pipe.encode_prompt,
        get_timesteps=get_timesteps,
        vae=pipe.vae,
    )

    CacheActivationsRunner(args, hooked_model, accelerator).run()


if __name__ == "__main__":
    run()

"""
Collect image-stream activations from FLUX.1-dev at the given hookpoints and save
them as a dataset for SAE training.
"""

import os
import sys

from simple_parsing import parse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
from accelerate import Accelerator
from diffusers import FluxPipeline

from ring.hooked_model.hooked_model_flux import HookedFluxModel
from ring.sae.cache_activations_runner import CacheActivationsRunner
from ring.sae.config import CacheActivationsRunnerConfig


def run():
    args = parse(CacheActivationsRunnerConfig)
    accelerator = Accelerator()

    # FLUX runs in bfloat16 (fp16 overflows its residual stream); `args.dtype`
    # is only the storage dtype of the cached activations.
    pipe = FluxPipeline.from_pretrained(
        args.model_name,
        revision=os.environ.get("MODEL_REVISION"),
        torch_dtype=torch.bfloat16,
    ).to(accelerator.device)

    hooked_model = HookedFluxModel(
        pipe,
        height=args.height,
        width=args.width,
        max_sequence_length=args.max_sequence_length,
        cache_dtype=args.torch_dtype,
    )

    CacheActivationsRunner(args, hooked_model, accelerator).run()


if __name__ == "__main__":
    run()

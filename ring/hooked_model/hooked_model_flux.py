"""
Hooked wrapper around a diffusers `FluxPipeline` (FLUX.1-dev).

FLUX.1-dev is guidance-distilled: guidance enters as an embedding and every step
is a single forward pass, so there is no uncond/cond batch to split (unlike
`retrieve()` / `retrieve_sd3()`, which `chunk(2)` the batch). Both
`transformer_blocks.N` and `single_transformer_blocks.N` return
`(encoder_hidden_states, hidden_states)` (diffusers >= 0.35); only the image
stream `output[1]` is cached, so the SAE never sees T5 tokens.
"""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux import (
    calculate_shift,
    retrieve_timesteps,
)

from ring.hooked_model.utils import locate_block


class HookedFluxModel:
    def __init__(
        self,
        pipe,
        height: int = 512,
        width: int = 512,
        max_sequence_length: int = 256,
        cache_dtype: torch.dtype = torch.float16,
    ):
        self.pipe = pipe
        self.model = pipe.transformer
        self.scheduler = pipe.scheduler
        self.vae = pipe.vae
        self.height = height
        self.width = width
        self.max_sequence_length = max_sequence_length
        self.cache_dtype = cache_dtype
        self.pipe.set_progress_bar_config(disable=True)

    def get_scheduler_timesteps(self, num_inference_steps: int, device) -> torch.Tensor:
        """Timesteps exactly as `FluxPipeline.__call__` builds them at this resolution,
        rounded to integers so they fit the dataset's uint16 `timestep` column."""
        vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
        image_seq_len = (self.height // (vae_scale * 2)) * (self.width // (vae_scale * 2))
        cfg = self.scheduler.config
        mu = calculate_shift(
            image_seq_len,
            cfg.get("base_image_seq_len", 256),
            cfg.get("max_image_seq_len", 4096),
            cfg.get("base_shift", 0.5),
            cfg.get("max_shift", 1.15),
        )
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        timesteps, _ = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu
        )
        return timesteps.round().to(torch.int64)

    def _register_cache_hook(self, position: str, cache_output: Dict):
        block = locate_block(position, self.model)

        def hook(module, input, output):
            image_tokens = output[1].detach().to(self.cache_dtype)
            if not torch.isfinite(image_tokens).all():
                raise RuntimeError(
                    f"non-finite activations at {position} after casting to "
                    f"{self.cache_dtype}; the cache would be corrupted"
                )
            cache_output.setdefault(position, []).append(image_tokens.cpu())

        return block.register_forward_hook(hook)

    @torch.no_grad()
    def run_with_cache(
        self,
        positions_to_cache: List[str],
        prompt: Union[str, List[str]],
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        generator: Optional[torch.Generator] = None,
        output_type: str = "latent",
        early_stop_steps: Optional[int] = None,
        **kwargs,
    ):
        """Returns (images, {"output": {position: (batch, steps, tokens, dim)}})."""
        cache_output: Dict[str, list] = {}
        hooks = [self._register_cache_hook(p, cache_output) for p in positions_to_cache]

        def stop_early(pipe, step, timestep, callback_kwargs):
            if early_stop_steps is not None and step + 1 >= early_stop_steps:
                pipe._interrupt = True
            return callback_kwargs

        try:
            images = self.pipe(
                prompt=prompt,
                height=self.height,
                width=self.width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                max_sequence_length=self.max_sequence_length,
                generator=generator,
                output_type=output_type,
                callback_on_step_end=stop_early,
            ).images
        finally:
            for h in hooks:
                h.remove()

        cache = {p: torch.stack(acts, dim=1) for p, acts in cache_output.items()}
        return images, {"output": cache}

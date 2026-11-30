"""
SAE latent scaling on FLUX block outputs (image stream), the FLUX counterpart of
`rece_common.make_gamma_hook`:

    x_new = x + (gamma - 1) * sum_{i in F} z_i * W_dec[:, i]          (raw scale)

Error-preserving: only the selected latents' contribution changes, the SAE's
reconstruction error stays in the activation. With `channel_norm` the decoder
lives in the standardized space, so the delta is mapped back by multiplying with
`ch_std` (no mean shift: it is a difference of two reconstructions).

`steps` restricts the edit to those denoising step indices. The paper edits at every step (steps=None).
"""

import torch

from ring.hooked_model.utils import locate_block
from ring.sae.sae import Sae


class StepCounter:
    """Denoising step index from the transformer's `timestep` kwarg: it falls
    monotonically within one pipeline call, so a rise marks a new generation;
    a repeat (true-CFG negative pass) stays on the same step."""

    def __init__(self):
        self.step, self.last_t = -1, None

    def __call__(self, module, args, kwargs):
        t = float(kwargs["timestep"].flatten()[0])
        if self.last_t is None or t > self.last_t:
            self.step = 0
        elif t < self.last_t:
            self.step += 1
        self.last_t = t


def make_flux_gamma_hook(
    sae: Sae, suppress_idx: torch.Tensor, gamma: float, counter=None, steps=None
):
    if sae.cfg.input_unit_norm:
        raise ValueError("per-token input_unit_norm deltas are not on the block-output scale")
    mask = torch.zeros(sae.num_latents, dtype=torch.bool, device=sae.device)
    mask[suppress_idx.to(sae.device)] = True
    scale = float(gamma) - 1.0

    @torch.no_grad()
    def hook(module, inp, out):
        enc_txt, hid = out
        if scale == 0.0 or (steps is not None and counter.step not in steps):
            return out
        b, t, d = hid.shape
        # fp32 into encode: raw FLUX activations can exceed the fp16 range; the
        # SAE casts to its own dtype only after channel normalization.
        top_acts, top_idx = sae.encode(hid.float())
        selected = top_acts * mask[top_idx].to(top_acts.dtype)
        delta = (sae.decode(selected, top_idx) - sae.b_dec).float()
        if sae.cfg.channel_norm:
            delta = delta * sae.ch_std
        x_new = hid.float() + scale * delta.view(b, t, d)
        return enc_txt, x_new.to(hid.dtype)

    return hook


def register_flux_gamma_hooks(
    transformer, saes: dict, indices: dict, gamma: float, steps=None
) -> list:
    handles, counter = [], None
    if steps is not None:
        steps, counter = set(steps), StepCounter()
        handles.append(transformer.register_forward_pre_hook(counter, with_kwargs=True))
    return handles + [
        locate_block(h, transformer).register_forward_hook(
            make_flux_gamma_hook(saes[h], indices[h], gamma, counter, steps)
        )
        for h in saes
    ]


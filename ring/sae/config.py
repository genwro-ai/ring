from dataclasses import dataclass

import torch
from simple_parsing import Serializable, list_field


@dataclass
class SaeConfig(Serializable):
    """
    Configuration for training a sparse autoencoder on a language model.
    """

    expansion_factor: int = 32
    """Multiple of the input dimension to use as the SAE dimension."""

    normalize_decoder: bool = True
    """Normalize the decoder weights to have unit norm."""

    num_latents: int = 0
    """Number of latents to use. If 0, use `expansion_factor`."""

    k: int = 32
    """Number of nonzero features."""

    batch_topk: bool = False
    """Train Batch-TopK SAEs"""

    sample_topk: bool = False
    """Take TopK latents per whole generated sample, not only per patch of the feature map"""

    input_unit_norm: bool = False

    channel_norm: bool = False
    """Standardize every input channel with fixed dataset mean/std before encoding
    (FLUX has massive-activation channels ~300x the median std). The stats are
    buffers saved in the checkpoint; set by the trainer from a dataset sample."""

    channel_norm_samples: int = 256

    channel_norm_massive_ratio: float = 0.0
    """If > 0, channel_norm touches only massive channels (std > ratio x median
    std): they are centred and scaled down to the median std; every other channel
    stays raw (mean 0, scale 1). 0 = standardize every channel."""
    """Number of dataset samples (each = all tokens of one image/timestep) used to
    estimate the channel_norm statistics."""

    multi_topk: bool = False
    """Use Multi-TopK loss."""


@dataclass
class TrainConfig(Serializable):
    sae: SaeConfig
    dataset_path: list[str] = list_field()

    effective_batch_size: int = 4096
    """Number of activation vectors in a batch."""

    num_workers: int = 1

    persistent_workers: bool = True
    prefetch_factor: int = 2

    grad_acc_steps: int = 1
    """Number of steps over which to accumulate gradients."""

    micro_acc_steps: int = 1
    """Chunk the activations into this number of microbatches for SAE training."""

    lr: float | None = None
    """Base LR. If None, it is automatically chosen based on the number of latents."""

    lr_scheduler: str = "constant"
    """
        Scheduler types:
       - "linear" = get_linear_schedule_with_warmup
       - "cosine" = get_cosine_schedule_with_warmup
       - "cosine_with_restarts" = get_cosine_with_hard_restarts_schedule_with_warmup
       - "polynomial" = get_polynomial_decay_schedule_with_warmup
       - "constant" =  get_constant_schedule
       - "constant_with_warmup" = get_constant_schedule_with_warmup
       - "inverse_sqrt" = get_inverse_sqrt_schedule
       - "reduce_lr_on_plateau" = get_reduce_on_plateau_schedule
       - "cosine_with_min_lr" = get_cosine_with_min_lr_schedule_with_warmup
       - "warmup_stable_decay" = get_wsd_schedule
    """

    lr_warmup_steps: int = 1000

    auxk_alpha: float = 0.0
    """Weight of the auxiliary loss term."""

    dead_feature_threshold: int = 10_000_000
    """Number of tokens after which a feature is considered dead."""

    feature_sampling_window: int = 100

    hookpoints: list[str] = list_field()
    """List of hookpoints to train SAEs on."""

    distribute_modules: bool = False
    """Store a single copy of each SAE, instead of copying them across devices."""

    save_every: int = 5000
    """Save SAEs every `save_every` steps."""

    log_to_wandb: bool = True
    run_name: str | None = None
    wandb_log_frequency: int = 1
    wandb_project: str = "sae_stable-diffusion-v1-4"

    def __post_init__(self):
        if self.run_name is None:
            variant = "patch_topk"
            if self.sae.batch_topk:
                variant = "batch_topk"
            elif self.sae.sample_topk:
                variant = "sample_topk"
            self.run_name = f"{variant}_expansion_factor{self.sae.expansion_factor}_k{self.sae.k}_multi_topk{self.sae.multi_topk}_auxk_alpha{self.auxk_alpha}"


@dataclass
class CacheActivationsRunnerConfig:
    hook_names: list[str] | None = None
    new_cached_activations_path: str | None = None
    dataset_name: str = "guangyil/laion-coco-aesthetic"
    split: str = "train"
    column: str = "caption"
    device: torch.device | str = "cuda"
    model_name: str = "sd-legacy/stable-diffusion-v1-5"
    dtype: str = "float16"
    num_inference_steps: int = 50
    seed: int = 42
    batch_size: int = 100
    num_workers: int = 8
    max_num_examples: int | None = None
    nudity_threshold: float | None = None
    """If set, keep only rows where `nudity_percentage` >= this value. Intended for AIML-TUDA/i2p."""
    cache_every_n_timesteps: int = 1
    collect_timestep_indices: list[int] | None = None
    """When set, only collect activations at these timestep indices (0-indexed). None = collect all."""
    guidance_scale: float = 9.0

    num_seeds: int = 1
    """Number of different random seeds (latent noise vectors) to use per prompt."""

    height: int = 512
    """FLUX only (collect_activations_flux.py): generation height."""
    width: int = 512
    """FLUX only: generation width."""
    max_sequence_length: int = 256
    """FLUX only: T5 sequence length, matching flux_checkpoint_generate.py."""

    hf_repo_id: str | None = None
    hf_num_shards: int | None = None
    hf_revision: str = "main"
    hf_is_private_repo: bool = False

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    def __post_init__(self):
        if self.new_cached_activations_path is None:
            self.new_cached_activations_path = f"activations/{self.dataset_name.split('/')[-1]}/{self.model_name.split('/')[-1]}/"
        if isinstance(self.hook_names, str):
            self.hook_names = [self.hook_names]

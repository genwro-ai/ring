import io
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from diffusers.utils.import_utils import is_xformers_available

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
from accelerate.utils import gather_object
from datasets import Array2D, Dataset, Features, Value, load_dataset
from datasets.fingerprint import generate_fingerprint
from huggingface_hub import HfApi
from tqdm import tqdm

from ring.hooked_model.hooked_model import HookedDiffusionModel
from ring.sae.config import CacheActivationsRunnerConfig

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True

TORCH_STRING_DTYPE_MAP = {
    "float16": "float16",
    "float32": "float32",
    torch.float16: "float16",
    torch.float32: "float32",
}


class CacheActivationsRunner:
    def __init__(
        self,
        cfg: CacheActivationsRunnerConfig,
        model: HookedDiffusionModel,
        accelerator,
    ):
        self.cfg = cfg
        self.accelerator = accelerator
        self.model = model
        # hacky way to prevent initializing those objects when using only load_and_push_to_hub()
        if self.cfg.hook_names is not None:
            # FLUX: xFormers' processor would replace FluxAttnProcessor and drop the
            # rotary embeddings, and the flow-matching scheduler has no
            # timestep_spacing/steps_offset, so the model supplies its own timesteps.
            is_flux = hasattr(self.model, "get_scheduler_timesteps")
            if is_xformers_available() and not is_flux:
                print("Enabling xFormers memory efficient attention")
                self.model.model.enable_xformers_memory_efficient_attention()
            self.model.model.to(self.accelerator.device)
            self.model.vae.to("cpu")
            self.features_dict = {hookpoint: None for hookpoint in self.cfg.hook_names}
            if is_flux:
                self.scheduler_timesteps = self.model.get_scheduler_timesteps(
                    self.cfg.num_inference_steps, self.accelerator.device
                )
            else:
                self.scheduler_timesteps = self.model.get_timesteps(
                    self.cfg.num_inference_steps,
                    self.model.scheduler.config.num_train_timesteps,
                    self.model.scheduler.config.timestep_spacing,
                    self.model.scheduler.config.steps_offset,
                    self.accelerator.device,
                )

            if self.cfg.dataset_name.endswith(".csv"):
                # local prompt CSV (e.g. the leak-free anchor+COCO set)
                self.dataset = load_dataset(
                    "csv", data_files=self.cfg.dataset_name, split="train"
                )
            else:
                self.dataset = load_dataset(
                    self.cfg.dataset_name,
                    split=self.cfg.split,
                )
            if self.cfg.nudity_threshold is not None:
                if "nudity_percentage" not in self.dataset.column_names:
                    raise ValueError(
                        f"nudity_threshold set but dataset {self.cfg.dataset_name} "
                        f"has no `nudity_percentage` column."
                    )
                before = len(self.dataset)
                self.dataset = self.dataset.filter(
                    lambda r: (
                        r["nudity_percentage"] is not None
                        and r["nudity_percentage"] >= self.cfg.nudity_threshold
                    )
                )
                print(
                    f"Filtered dataset by nudity_percentage >= {self.cfg.nudity_threshold}: "
                    f"{before} -> {len(self.dataset)} rows"
                )
            keep_cols = [c for c in self.dataset.column_names if c == self.cfg.column]
            drop_cols = [c for c in self.dataset.column_names if c not in keep_cols]
            if drop_cols:
                self.dataset = self.dataset.remove_columns(drop_cols)

            self.dataset = self.dataset.shuffle(self.cfg.seed)
            if limit := self.cfg.max_num_examples:
                limit = min(limit, len(self.dataset))
                self.dataset = self.dataset.select(range(limit))

            self.num_examples = len(self.dataset)
            self.dataloader = self.get_batches(self.dataset, self.cfg.batch_size)
            self.n_buffers = len(self.dataloader) * self.cfg.num_seeds

    @staticmethod
    def get_batches(items, batch_size):
        num_batches = (len(items) + batch_size - 1) // batch_size
        batches = []

        for i in range(num_batches):
            start_index = i * batch_size
            end_index = min((i + 1) * batch_size, len(items))
            batch = items[start_index:end_index]
            batches.append(batch)

        return batches

    @staticmethod
    def _consolidate_shards(
        source_dir: Path, output_dir: Path, copy_files: bool = True
    ) -> Dataset:
        """Consolidate sharded datasets into a single directory without rewriting data.

        Each of the shards must be of the same format, aka the full dataset must be able to
        be recreated like so:

        ```
        ds = concatenate_datasets(
            [Dataset.load_from_disk(str(shard_dir)) for shard_dir in sorted(source_dir.iterdir())]
        )

        ```

        Sharded dataset format:
        ```
        source_dir/
            shard_00000/
                dataset_info.json
                state.json
                data-00000-of-00002.arrow
                data-00001-of-00002.arrow
            shard_00001/
                dataset_info.json
                state.json
                data-00000-of-00001.arrow
        ```

        And flattens them into the format:

        ```
        output_dir/
            dataset_info.json
            state.json
            data-00000-of-00003.arrow
            data-00001-of-00003.arrow
            data-00002-of-00003.arrow
        ```

        allowing the dataset to be loaded like so:

        ```
        ds = datasets.load_from_disk(output_dir)
        ```

        Args:
            source_dir: Directory containing the sharded datasets
            output_dir: Directory to consolidate the shards into
            copy_files: If True, copy files; if False, move them and delete source_dir
        """
        first_shard_dir_name = "shard_00000"  # shard_{i:05d}

        assert source_dir.exists() and source_dir.is_dir()
        assert (
            output_dir.exists()
            and output_dir.is_dir()
            and not any(p for p in output_dir.iterdir() if not p.name == ".tmp_shards")
        )
        if not (source_dir / first_shard_dir_name).exists():
            raise Exception(f"No shards in {source_dir} exist!")

        transfer_fn = shutil.copy2 if copy_files else shutil.move

        # Move dataset_info.json from any shard (all the same)
        transfer_fn(
            source_dir / first_shard_dir_name / "dataset_info.json",
            output_dir / "dataset_info.json",
        )

        arrow_files = []
        file_count = 0

        for shard_dir in sorted(source_dir.iterdir()):
            if not shard_dir.name.startswith("shard_"):
                continue

            # state.json contains arrow filenames
            state = json.loads((shard_dir / "state.json").read_text())

            for data_file in state["_data_files"]:
                src = shard_dir / data_file["filename"]
                new_name = f"data-{file_count:05d}-of-{len(list(source_dir.iterdir())):05d}.arrow"
                dst = output_dir / new_name
                transfer_fn(src, dst)
                arrow_files.append({"filename": new_name})
                file_count += 1

        new_state = {
            "_data_files": arrow_files,
            "_fingerprint": None,  # temporary
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }

        # fingerprint is generated from dataset.__getstate__ (not including _fingerprint)
        with open(output_dir / "state.json", "w") as f:
            json.dump(new_state, f, indent=2)

        ds = Dataset.load_from_disk(str(output_dir))
        fingerprint = generate_fingerprint(ds)
        del ds

        with open(output_dir / "state.json", "r+") as f:
            state = json.loads(f.read())
            state["_fingerprint"] = fingerprint
            f.seek(0)
            json.dump(state, f, indent=2)
            f.truncate()

        if not copy_files:  # cleanup source dir
            shutil.rmtree(source_dir)

        return Dataset.load_from_disk(output_dir)

    @torch.no_grad()
    def _create_shard(
        self,
        buffer: torch.Tensor,  # buffer shape: "bs num_inference_steps+1 d_sample_size d_in",
        hook_name: str,
    ) -> Dataset:
        batch_size, n_steps, d_sample_size, d_in = buffer.shape

        # Filter buffer by explicit timestep indices or by every N steps
        if self.cfg.collect_timestep_indices is not None:
            indices = self.cfg.collect_timestep_indices
            buffer = buffer[:, indices, :, :]
            selected_timesteps = self.scheduler_timesteps[indices]
        else:
            buffer = buffer[:, :: self.cfg.cache_every_n_timesteps, :, :]
            selected_timesteps = self.scheduler_timesteps[
                :: self.cfg.cache_every_n_timesteps
            ]

        activations = buffer.reshape(-1, d_sample_size, d_in)
        timesteps = selected_timesteps.repeat(batch_size)

        shard = Dataset.from_dict(
            {
                "activations": activations,
                "timestep": timesteps,
            },
            features=self.features_dict[hook_name],
        )
        return shard

    def create_dataset_feature(self, hook_name, d_in, d_out):
        self.features_dict[hook_name] = Features(
            {
                "activations": Array2D(
                    shape=(
                        d_in,
                        d_out,
                    ),
                    dtype=TORCH_STRING_DTYPE_MAP[self.cfg.dtype],
                ),
                "timestep": Value(dtype="uint16"),
            }
        )

    @torch.no_grad()
    def run(self) -> dict[str, Dataset]:
        ### Paths setup
        assert self.cfg.new_cached_activations_path is not None

        final_cached_activation_paths = {
            n: Path(os.path.join(self.cfg.new_cached_activations_path, n))
            for n in self.cfg.hook_names
        }

        if self.accelerator.is_main_process:
            for path in final_cached_activation_paths.values():
                path.mkdir(exist_ok=True, parents=True)
                if any(path.iterdir()):
                    raise Exception(
                        f"Activations directory ({path}) is not empty. Please delete it or specify a different path. Exiting the script to prevent accidental deletion of files."
                    )

            tmp_cached_activation_paths = {
                n: path / ".tmp_shards/"
                for n, path in final_cached_activation_paths.items()
            }
            for path in tmp_cached_activation_paths.values():
                path.mkdir(exist_ok=False, parents=False)

        self.accelerator.wait_for_everyone()

        ### Create temporary sharded datasets
        if self.accelerator.is_main_process:
            print(
                f"Started caching {self.num_examples} prompts "
                f"× {self.cfg.num_seeds} seeds = "
                f"{self.num_examples * self.cfg.num_seeds} activations"
            )

        shard_idx = 0
        with tqdm(
            total=self.n_buffers,
            desc="Caching activations",
            disable=not self.accelerator.is_main_process,
        ) as pbar:
            for batch_idx, batch in enumerate(self.dataloader):
                for seed_idx in range(self.cfg.num_seeds):
                    # vary noise across batches too: with a per-seed-only seed,
                    # every batch redraws the identical latent sequence, so
                    # duplicate prompt texts at the same batch position (the
                    # anchor rows) would collapse to identical samples.
                    generator = torch.Generator(
                        device=self.accelerator.device
                    ).manual_seed(
                        self.cfg.seed + batch_idx * self.cfg.num_seeds + seed_idx
                    )

                    with self.accelerator.split_between_processes(batch) as prompt:
                        prompt = prompt[self.cfg.column]
                        early_stop_steps = (
                            max(self.cfg.collect_timestep_indices) + 1
                            if self.cfg.collect_timestep_indices is not None
                            else None
                        )
                        _, acts_cache = self.model.run_with_cache(
                            prompt=prompt,
                            output_type="latent",
                            num_inference_steps=self.cfg.num_inference_steps,
                            positions_to_cache=self.cfg.hook_names,
                            guidance_scale=self.cfg.guidance_scale,
                            generator=generator,
                            early_stop_steps=early_stop_steps,
                        )

                    self.accelerator.wait_for_everyone()

                    # Gather and process each hook's activations separately
                    gathered_buffer = {}
                    for hook_name in self.cfg.hook_names:
                        gathered_buffer[hook_name] = acts_cache["output"][hook_name]
                    gathered_buffer = gather_object([gathered_buffer])  # list of dicts

                    if self.accelerator.is_main_process:
                        for hook_name in self.cfg.hook_names:
                            gathered_buffer_acts = torch.cat(
                                [
                                    gathered_buffer[j][hook_name]
                                    for j in range(len(gathered_buffer))
                                ],
                                dim=0,
                            )
                            if self.features_dict[hook_name] is None:
                                self.create_dataset_feature(
                                    hook_name,
                                    gathered_buffer_acts.shape[-2],
                                    gathered_buffer_acts.shape[-1],
                                )

                            print(f"{hook_name=} {gathered_buffer_acts.shape=}")

                            shard = self._create_shard(gathered_buffer_acts, hook_name)

                            shard.save_to_disk(
                                f"{tmp_cached_activation_paths[hook_name]}/shard_{shard_idx:05d}",
                                num_shards=1,
                            )
                            del gathered_buffer_acts, shard
                        del gathered_buffer

                    shard_idx += 1
                    pbar.update(1)

        ### Concat sharded datasets together, shuffle and push to hub
        datasets = {}

        if self.accelerator.is_main_process:
            for hook_name, path in tmp_cached_activation_paths.items():
                datasets[hook_name] = self._consolidate_shards(
                    path, final_cached_activation_paths[hook_name], copy_files=False
                )
                print(f"Consolidated the dataset for hook {hook_name}")

                with open(
                    final_cached_activation_paths[hook_name]
                    / "cache_activations_runner_cfg.json",
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        asdict(self.cfg), f, indent=2, ensure_ascii=False, default=str
                    )

            if self.cfg.hf_repo_id:
                print("Pushing to hub...")
                for hook_name, dataset in datasets.items():
                    dataset.push_to_hub(
                        repo_id=f"{self.cfg.hf_repo_id}_{hook_name}",
                        num_shards=self.cfg.hf_num_shards or self.n_buffers,
                        private=self.cfg.hf_is_private_repo,
                        revision=self.cfg.hf_revision,
                    )

                meta_io = io.BytesIO()
                meta_contents = json.dumps(
                    asdict(self.cfg), indent=2, ensure_ascii=False
                ).encode("utf-8")
                meta_io.write(meta_contents)
                meta_io.seek(0)

                api = HfApi()
                api.upload_file(
                    path_or_fileobj=meta_io,
                    path_in_repo="cache_activations_runner_cfg.json",
                    repo_id=self.cfg.hf_repo_id,
                    repo_type="dataset",
                    commit_message="Add cache_activations_runner metadata",
                )

        return datasets

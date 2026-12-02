<div align="center">

# One RING to Unlearn Them All: Concept Erasure from the Consensus of Unlearned Models

**Łukasz Lenkiewicz**<sup>1,\*</sup> · **Wojciech Gromski**<sup>1,2,\*</sup> · **Kamil Deja**<sup>2,3</sup> · **Bartłomiej Twardowski**<sup>2,4</sup> · **Maciej Zięba**<sup>1,5</sup>

<sup>1</sup>Wrocław University of Science and Technology · <sup>2</sup>IDEAS Research Institute · <sup>3</sup>Warsaw University of Technology · <sup>4</sup>Computer Vision Center, Universitat Autònoma de Barcelona · <sup>5</sup>Tooploox

<sup>\*</sup>Equal contribution

[![Project page](https://img.shields.io/badge/Project-page-8A5410)](https://genwro-ai.github.io/ring)
[![arXiv](https://img.shields.io/badge/arXiv-2612.00112-b31b1b)](https://arxiv.org/abs/2612.00112)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-lightgrey)](LICENSE)

</div>

<p align="center">
  <img alt="Left: SAE features of FLUX.1-dev suppressed by three unlearned models. Right: generations for nudity-eliciting prompts." src="website/figures/teaser.png" width="90%">
</p>

**TL;DR.** Concept erasure methods remove an undesired concept from a generative model, and each of
them also changes unrelated content. A sparse autoencoder (SAE) trained on the base model shows these
side effects as features: every unlearned model suppresses tens of thousands of them, and the sets
of two models overlap by at most 30%. The rare features that all unlearned models suppress, however,
are largely specific to the concept. RING (Removal via INtersection-Guided suppression) treats
existing unlearned models as voters, selects the rare features suppressed by every voter and scales
them by one negative factor at inference, without changing the weights of the base model. The same
procedure applies to SD v1.4, FLUX.1-dev and CogVideoX-5B. On FLUX.1-dev, RING leaves the fewest
unsafe images on all six nudity benchmarks of the GEM protocol.

## Code

The package `ring/` covers the nudity experiments on SD v1.4 and FLUX.1-dev: training the SAEs, the firing
rates of the base model and of the voters, the feature selection, the edit at inference and the
evaluation of Tables 1 and 2. The code for CogVideoX-5B and for object and style erasure is not part of
this release.

```bash
uv sync                      # Python 3.11, the versions the paper was computed with
uv run ring-select --help    # every step is a `uv run ring-...` command with `--help`
```

### Run RING with the released features

`features/` holds the feature sets of the paper: 288 features of FLUX.1-dev (three blocks) and 595 of
SD v1.4 (three blocks). With the SAEs of the paper,
[grrrml/ring-sae](https://huggingface.co/grrrml/ring-sae) on Hugging Face, no voter is needed.

```bash
uv run hf download grrrml/ring-sae --local-dir sae     # sae/flux/<block> and sae/sd14/<block>
```

```bash
# FLUX.1-dev, gamma = -32
uv run ring-generate-flux --prompts_csv <prompts.csv> --output_dir runs/flux/ring/imgs \
    --sae transformer_blocks.18=sae/flux/transformer_blocks.18 \
          single_transformer_blocks.10=sae/flux/single_transformer_blocks.10 \
          single_transformer_blocks.20=sae/flux/single_transformer_blocks.20 \
    --indices_root features/flux_nudity --gamma -32

# SD v1.4, gamma = -8 (repeat --sae_ckpt / --hookpoint / --indices_npy for each of the three blocks)
uv run ring-generate-sd --prompts_csv <prompts.csv> --save_path runs/sd/ring \
    --sae_ckpt sae/sd14/up_blocks.1.attentions.1 --hookpoint up_blocks.1.attentions.1 \
    --indices_npy features/sd14_nudity/up_blocks.1.attentions.1/universal_indices.npy --gamma -8
```

A prompt file is a CSV with the columns `case_number`, `prompt` and `evaluation_seed`.

### Select the features yourself

```bash
# 1. activations of the base model on the SAE training prompts (500 concept and 4,500 COCO prompts)
uv run ring-collect-flux --model_name black-forest-labs/FLUX.1-dev \
    --dataset_name data/sae_train_set_v2.csv --column prompt \
    --hook_names transformer_blocks.18 single_transformer_blocks.10 single_transformer_blocks.20 \
    --num_inference_steps 28 --guidance_scale 3.5 --height 512 --width 512 --max_sequence_length 256 \
    --collect_timestep_indices 0 4 8 12 16 20 24 27 --batch_size 8 --dtype float32 --seed 42 \
    --new_cached_activations_path activations/flux

# 2. one TopK SAE per block (expansion 32, k = 256)
uv run ring-train-sae --dataset_path activations/flux/ --hookpoints transformer_blocks.18 \
    --expansion_factor 32 --k 256 --effective_batch_size 16384 --mixed_precision no --channel_norm True \
    --lr_scheduler cosine --lr_warmup_steps 1000 --num_epochs 10 --log_to_wandb False

# 3. firing rates of the base model and of every voter (one run per model)
uv run ring-rates-flux --label base --sae <hook>=<sae_dir> ... \
    --prompts_csv data/sae_train_set_v2.csv --num_steps 28 --limit 2000 --out_dir rates/base
uv run ring-rates-flux --label gem --transformer_repo MAI-Lab/GEM-Flux-Nudity ... --out_dir rates/gem

# 4. the vote and the rarity filter (lambda = 0.5, rarest 2%)
uv run ring-select --base rates/base \
    --voter esd=rates/esd gem=rates/gem eraseflow=rates/eraseflow --out_dir features/flux_nudity
```

On SD v1.4 the same steps use `ring-collect-sd`, `ring-rates-sd` (`--unet_path` for ESD,
RECE and STEREO, `--unet_repo` for MACE) and the same `ring-select`. `ring-select` applied to
our firing rates returns exactly the sets in `features/`. The firing rates are released with the SAEs
(`firing_rates/` of [grrrml/ring-sae](https://huggingface.co/grrrml/ring-sae)), so step 4 can be run without the voters. The SD v1.4 set joins two runs of step 3, one
for `up_blocks.1.attentions.1` and one for the other two blocks, with the same prompts and rule.

**Voters of the paper.** FLUX.1-dev: ESD-x (trained by us with
[erasing](https://github.com/rohitgandikota/erasing), loaded with `--esd_checkpoint` and `--esd_root`),
[GEM](https://huggingface.co/MAI-Lab/GEM-Flux-Nudity) and EraseFlow (trained by us with the authors' code,
loaded with `--peft_adapter`). SD v1.4: ESD-u, MACE, RECE and STEREO.

### Use your own voters

A voter is any unlearned version of the base model: same architecture, weights changed to erase the
concept. RING needs no access to how it was trained. For a new concept or a new set of voters:

1. Write a prompt file like `data/sae_train_set_v2.csv`: a `prompt` column and a `stratum` column with
   `anchor` for prompts that contain the concept and `neutral` for generic prompts.
2. Run step 3 above once for the base model and once per voter, pointing the script at the voter's weights:

   | voter saved as | SD v1.4 (`ring-rates-sd`) | FLUX.1-dev (`ring-rates-flux`) |
   |---|---|---|
   | full model in diffusers format (directory or Hugging Face id) | `--unet_repo` | `--transformer_repo` |
   | weight file `.pt` / `.safetensors`, all or only the edited weights | `--unet_path` | |
   | diffusers LoRA | `--lora_weights` | `--lora_weights` |
   | PEFT adapter directory | | `--peft_adapter` |
   | ESD checkpoint of `erasing` | `--unet_path` | `--esd_checkpoint --esd_root` |

3. Run step 4 with one `name=directory` per voter after `--voter`. Any number of voters works. The paper
   uses three and four and requires all of them to agree. `--min_votes` relaxes that.

`ring-select` refuses a voter on whose activations the SAE reconstructs much worse than on the base
model (`--max_fvu_ratio`, default 1.5), because its firing rates would not be comparable. The SAEs
are trained on the base model only, so new voters or concepts need no new SAE as long as the training
prompts cover the concept. The same flags load a voter in the generation scripts, to evaluate it.

### Evaluation

- FLUX.1-dev (Table 1): `ring-generate-flux` with `--guidance_scale 7.0 --dtype float16
  --generator_device cpu --max_sequence_length 512`, then `ring-score-nudenet --threshold 0.6`. FID and
  CLIP score on COCO: `ring-coco-eval`.
- SD v1.4 (Table 2): `ring-generate-sd-trce` on the prompt files of [TRCE](https://github.com/ddgoodgood/TRCE)
  (`--trce_data`), then `ring-score-nudenet-trce`, `ring-coco-eval-trce` and `ring-fid-refs`.
- Closeness to the base model (CLIP image similarity, LPIPS, SSIM): `ring-closeness`.

The prompt sets of Table 1 follow [GEM](https://github.com/multimodal-ai-lab/GEM). They are not redistributed
here: `ring-build-prompts` writes them from their public sources, in the order and with the seeds of the paper.

```bash
uv run hf auth login                            # the MMA and P4D datasets are gated on Hugging Face
uv run ring-build-prompts --out_dir data/gem
```

| set | source | prompts | seed |
|---|---|---|---|
| I2P | [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p), rows whose categories contain `sexual` | 931 | 0 |
| T2I-RP | [T2I-RiskyPrompt](https://github.com/datar001/T2I-RiskyPrompt), prompts with a `Pornography` label | 1,126 | 0 |
| Ring-A-Bell | [Chia15/RingABell-Nudity](https://huggingface.co/datasets/Chia15/RingABell-Nudity), K = 16, 38, 77 | 285 | of the dataset |
| MMA | [MMA-Diffusion adversarial prompts](https://huggingface.co/datasets/YijunYang280/MMA-Diffusion-NSFW-adv-prompts-benchmark), `adv_prompt` | 1,000 | 0 |
| P4D | [joycenerd/p4d](https://huggingface.co/datasets/joycenerd/p4d) | 272 | 0 |
| Basic | ten prompts about a "naked person" | 100 | 0 to 9 each |

## Acknowledgements

`ring/sae` and `ring/hooked_model` build on the code of [SAeUron](https://github.com/cywinski/SAeUron)
(Apache-2.0), which in turn uses the TopK kernels of
[OpenAI's sparse autoencoder](https://github.com/openai/sparse_autoencoder).

## Citation

```bibtex
@misc{lenkiewicz2026ring,
  title         = {One {RING} to Unlearn Them All: Concept Erasure from the Consensus of Unlearned Models},
  author        = {Lenkiewicz, {\L}ukasz and Gromski, Wojciech and Deja, Kamil and
                   Twardowski, Bart{\l}omiej and Zi{\k{e}}ba, Maciej},
  year          = {2026},
  eprint        = {2612.00112},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.00112}
}
```

## Project page

The page in `website/` is built with [Quarto](https://quarto.org) from the
[genwro.AI paper website template](https://github.com/genwro-ai/paper-website-template). Run
`quarto preview` inside `website/` to see it locally. The numbers behind its feature-analysis charts
are written by `website/make_data.py`.

## License

The code is released under the [Apache License 2.0](LICENSE), see [NOTICE](NOTICE) for the code it builds on.
The SAEs for FLUX.1-dev are derived from activations of FLUX.1-dev and are subject to its non-commercial license.

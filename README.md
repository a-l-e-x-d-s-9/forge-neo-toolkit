# Forge Neo Toolkit

Create gallery grids on demand, customize X/Y/Z plot labels and row numbers, and preserve source aspect ratios in img2img.

[Installation](#installation) · [Performance settings](docs/performance.md) · [Secondary GPU](#secondary-gpu) · [On-demand grids](#on-demand-grids) · [Img2img dimensions](#img2img-dimensions) · [Test grid API](#test-grid-api)

## Performance and diagnostics

Open **Settings → Forge Neo Toolkit** for GPU management, model options, text encoding, grid optimizations, memory management, experimental features and diagnostics. Controls that require missing Forge hooks are hidden. Existing option keys still work. See the [configuration guide](docs/performance.md) for hardware profiles, compatibility and API examples.

Open **Toolkit status** and select **Refresh status** to see the current or last job. Expand **Cache management** there to release an idle Anima decoder without unloading Forge’s checkpoint.

## Secondary GPU

On Forge Neo builds that include upstream fixes #1743 and #1744, open **Settings → Forge Neo Toolkit → GPU management** and enable **Automatically use a secondary GPU for Krea 2 and MOSS text encoders**. Apply settings. This is opt-in. Both GPUs must be visible to Forge at startup. Forge keeps its primary device for diffusion.

- Toolkit checks available memory when a job starts. In Automatic mode it chooses the eligible secondary CUDA device with the most free memory. The default minimum is 6 GiB. Forge may still offload part of the encoder to RAM.
- Krea 2 and BF16 MOSS are eligible at all resolutions. Tensor-wise INT8 MOSS is eligible from 1,572,864 pixels (1024 × 1536 in either orientation). Turn off **Allow secondary encoding for tensor-wise INT8 MOSS** to keep it on the primary GPU. This threshold is based on tests with a 4060 Ti and 2080. Performance depends on hardware and the workload.
- Other models keep their normal placement. Explicit text encoder placement, CPU text encoding and GPU-only launch flags take precedence. Switching devices can change pixels for a fixed seed.
- For API jobs, set `forge_optimize_text_encoder_device` in `override_settings`. Optional controls are `neo_encoder_free_gib` and `neo_encoder_large_moss`. The next job reevaluates placement without reloading the diffusion checkpoint.

### Anima asynchronous VAE (experimental)

On a Forge build with the local `modules.processing.batch_decoder` hook, enable **Decode Anima images on a secondary GPU while sampling the next image** under **Settings → Forge Neo Toolkit → Experimental features**. This setting is independent of automatic text encoder placement. For an API job use `neo_anima_async_vae` in `override_settings`. Stock builds without the hook hide this setting.

The optional [Forge core patch](compat/anima-batch-decoder.patch) targets Forge Neo `137a0bb8`. It keeps Forge’s own image processing and save callbacks on the generation thread. On that revision, with Toolkit installed in `extensions/forge-neo-toolkit`, run these commands from the Forge root if the hook is missing, then restart Forge.

```sh
git apply --check extensions/forge-neo-toolkit/compat/anima-batch-decoder.patch &&
git apply extensions/forge-neo-toolkit/compat/anima-batch-decoder.patch
```

Use Anima txt2img with batch size 1, at least two iterations and Full VAE decoding. Automatic placement puts a private FP16 copy of the Wan VAE on the eligible secondary CUDA device with the most free memory. The decoder inherits the encoder minimum unless you specify its own minimum. **FP16 can change pixels for the same seed.** Disable the setting to reproduce normal Forge output.

One decode can overlap the next sampling pass. Forge runs postprocessing and saving in order on the generation thread and drains the last image before building the grid. Postprocessing can therefore run one iteration later. Disable this option for extensions that need their postprocessing to finish before the next sample starts. Hires fix, active ADetailer, X/Y/Z cells, tiled decoding and explicit VAE placement use the normal path. If secondary decoding fails, Forge retries that latent normally and uses the normal decoder for the rest of the job.

For repeated jobs, enable **Reuse the secondary Anima decoder across compatible jobs** or set `neo_keep_anima_vae` in `override_settings`. The default is off. This requires asynchronous decoding and keeps one private decoder in GPU memory between jobs (about 242 MiB for the tested Wan VAE). It saves the cost of copying the decoder on subsequent jobs. Toolkit checks free memory again for each job and discards the copy on model unload, script unload, incompatible generation, interruption or decoding failure.

### Background prompt encoding

On Forge Neo builds with Batched Conditioning (tested on `137a0bb8`), set **Settings → Optimizations → Batch Prompt Encoding** above 1. Toolkit enables **Encode upcoming Krea 2 and MOSS prompts during sampling** by default when the text encoder and diffusion model are on different CUDA devices. Disable it under **Forge Neo Toolkit → Text encoding** or set `neo_background_encoding` to false for a job. The group size is controlled by `deferred_sampling_group_size`.

Forge parses both current and upcoming prompts. For multi-iteration txt2img jobs, **Refill groups of upcoming prompts during sampling** uses the Batch Prompt Encoding value as its target. With a target of 12, the worker prepares up to 12 future iterations. At the default refill threshold, when four or fewer remain, it refills toward 12. The worker finishes its current request when sampling ends, so Forge can safely change model state before the next iteration. The Qwen engines still encode individual lines within each group. Set `neo_adaptive_prefetch` to false to restore the original fixed groups.

Forge validates the encoder and LoRA context before cache reuse. The byte budget stays bounded. Grid and Replay jobs retain their script-defined groups. Grid scripts with a `preview_prompt_prefetch` hook can predict seeded prompt variations on a copy.

Toolkit can also prepare text containing emphasis syntax such as `(blue:1.3)` and `[flowers]` on the secondary GPU. The supported Krea 2 and MOSS Qwen engines receive the original text and keep their native behavior with numerical weights disabled. Toolkit isolates the encoder's metadata during preview and restores `Emphasis: None` when Forge actually uses the cached result. Unrecognized encoder implementations keep weighted prompts on the main thread.

Single-GPU jobs, reference conditioning, Hires fix, refiners and unsupported models skip background encoding. A failed speculative request falls back to encoding when the real prompt is needed.

### Krea 2 diffusion steps (experimental)

Four independent switches under **Settings → Forge Neo Toolkit → Model optimizations** default to enabled for compatible CUDA txt2img runs, including grid cells. They apply to the Krea 2 transformer blocks during sampling. Hires fix, references, refiners, partial model loads and online weight patches bypass these paths.

| Setting and API key | What changes | Toolkit status counter |
| --- | --- | --- |
| Native grouped-query attention (`neo_krea_gqa`) | SageAttention 2 processes the original key and value heads without expanding them first. | Krea native GQA calls |
| Fast FP8 accumulation (`neo_krea_fast_accum`) | Uses reduced accumulation precision for eligible FP8 matrix products. This can change pixels. Disable it first if quality changes. | Krea fast FP8 calls |
| Reuse FP8 inputs (`neo_krea_fp8_reuse`) | Shares a converted activation across the attention projections or the two feed-forward inputs within a block. | Krea FP8 input reuses |
| Rotary embeddings (`neo_krea_positions`) | Reuses the frequency tensor for one spatial grid and sequence size at a time. A different aspect ratio invalidates it. | Krea position hits |

Both FP8 options require Forge's `--fast-fp8` with plain E4M3 or Forge’s tensor-scaled E4M3 linear layers. Scaled checkpoints keep their per-layer weight scales, including updates from LoRAs. Only projections sharing an input and its scale reuse a conversion. Layers configured for full-precision multiplication use Forge’s normal path. The switches do not change checkpoint storage. Refresh **Toolkit status** after sampling. Zero counts indicate that the corresponding path was unused. To compare with stock diffusion blocks, turn off all four switches and repeat the same seed, prompt, resolution and LoRA combination.

### Krea 2 text reuse across sampling steps (experimental)

Under **Settings → Forge Neo Toolkit → Model optimizations**, **Reuse Krea 2 text processing across sampling steps** (`neo_krea_step_cache`, enabled by default) caches the diffusion model’s text fusion and projection. It works independently of background prompt encoding and grid reuse. It keeps a copy of one text input up to 64 MiB plus its processed features on the same device. The cache expires when sampling finishes or is interrupted.

In **Toolkit status**, compare **Krea text computations** and **Krea step cache hits**. An eight-step run with one model call per step and unchanged conditioning should show one computation and seven hits. The counters accumulate across batches. A change in conditioning or weight patch IDs triggers a fresh computation. Disable the option to compare timing and output with the same checkpoint, seed and prompt.

### Krea 2 LoRA grids

Two options under **Settings → Forge Neo Toolkit → Grid optimizations** default to on for compatible X/Y/Z plots. Each can be disabled independently in the UI or via API overrides.

- **Keep unchanged Krea 2 layers on the GPU between grid rows** (`neo_grid_resident`) applies to fully loaded CUDA models using `float8-e4m3fn`. When the next LoRA combination targets the same weights, Forge restores those weights from its original CPU backups and applies the new combination. Other layers stay on the GPU. Partial loads, changes in the target weights and on-the-fly LoRAs use the standard loader.
- **Reuse matching Krea 2 text embeddings between grid rows** (`neo_grid_text`) requires background encoding and grouped prompts. Automatic row matching handles compatible seed columns. An explicit `deferred_sampling_group_size` takes priority over automatic matching. Only matching prompt inputs from the same plot and unchanged text encoder can reuse embeddings. Changes to diffusion-only LoRAs are allowed. A LoRA that patches the text encoder disables this reuse. The cache shares Forge’s existing memory budget and ends with the plot.

Tested with Forge Neo `f8fb5427`. Both options work independently of cell batching.

### Hires fix

**Reuse matching Krea 2 and MOSS text features during Hires fix** is independent of secondary GPU placement. Both passes still use Forge’s prompt parser and schedules. Within one batch, matching text can reuse raw Qwen features when the prompts, networks and checkpoint agree. References, refiners and custom second-pass modules bypass reuse. Set `neo_hires_text` to false to disable it. Both new options default to enabled under **Settings → Forge Neo Toolkit → Grid optimizations**.

## Long txt2img jobs

**Keep only the latest txt2img batch of latents** lets Forge release older sampling tensors as the job progresses. All generated images remain available for saving and grids. This setting defaults to off for compatibility with scripts that read the full `latents_after_sampling` history. It requires Forge Neo with Batched Conditioning.

API clients can set `neo_limit_latent_history` to `true` and `live_previews_enable` to `false` in `override_settings`. Use `override_settings_restore_afterwards: true` to restore interactive settings after the job. Check `/sdapi/v1/options` for supported keys first.

## X/Y/Z plot (Neo Toolkit)

Use this plot to follow a row across a wide comparison grid. The example below uses solid colors as image placeholders. Row 2 shows how adjacent LoRA tags wrap onto separate lines. The numbers repeat between columns 1 and 2, then 3 and 4.

![Midnight grid with alternating rows, wrapped LoRA labels and numbered image pairs](docs/images/xyz-grid.png)

### Set up a plot

Restart Forge after installing or updating the toolkit. In **txt2img** or **img2img**, select **X/Y/Z plot (Neo Toolkit)** from the Script menu. Choose your axes as you would in Forge’s built-in plot and leave **Draw legend** enabled. The original **X/Y/Z plot** remains available.

![Forge controls with axis selectors and three panels for grid layout, seeds and output, and row numbers](docs/images/xyz-controls.png)

- **Grid layout** controls the theme, row count and spacing. **Midnight** (default) and **Light stripes** alternate row colors. **Charcoal** uses a solid dark background and **Classic** uses black text on white.
- **Seeds & output** groups Forge’s seed variations, individual image and subgrid options, and text input mode.
- **Row numbers** lets you toggle **Large index beside label** and **Index between pairs** independently. Both start enabled. The smaller numbers default to 22 px in the middle of each gap. You can move them to the top or bottom and change their size.

The **Grid margins** setting stays fixed even for multi-digit numbers. If a number needs more space, its box overlaps the image edges in the plot. The individual images stay unchanged.

### API settings

Set `script_name` to `X/Y/Z plot (Neo Toolkit)`. Keep the standard 19 Forge Neo plot arguments in order and append these five values to `script_args`.

| Argument | Setting | Default | Accepted values |
| --- | --- | --- | --- |
| 20 | Theme | `"Midnight"` | `"Midnight"`, `"Charcoal"`, `"Light stripes"`, `"Classic"` |
| 21 | Large index beside label | `true` | `true` or `false` |
| 22 | Index between pairs | `true` | `true` or `false` |
| 23 | Position | `"Middle"` | `"Top"`, `"Middle"`, `"Bottom"` |
| 24 | Between-image size | `22` | 8–96 pixels |

## On-demand grids

Create a grid from the current **txt2img** or **img2img** gallery whenever you want one. Automatic grid creation can stay off.

1. Generate at least two images in one run.
2. Click **▦** next to Save ZIP below the preview. The grid opens in the gallery and the individual images remain available.
3. Click **💾 Save** with the grid selected. Enable **When using the "Save" button, only save the selected image** if you want just the grid. You can also download the preview directly.

The button uses Forge Neo’s grid layout, background and batch size. It skips existing native grids and replaces its own previous grid. It uses the first individual image’s generation information. The toolbar Save action keeps the manual save directory and uses Forge Neo’s automatic grid naming and file format settings. Numbered grids use the `grid-0000` sequence in that directory. With extended grid filenames enabled, Forge applies your configured filename pattern.

The preview download button and **Save image as** use the grid filename and format at preview time. Numbering uses the next available grid number in the toolbar Save directory. Creating the preview only writes temporary files. Browser downloads to a different folder do not advance Forge’s counter, and the browser may add a suffix for duplicate names. A later toolbar Save uses the date and time of that save.

## Img2img dimensions

In **Resize to**, enable **Preserve source aspect ratio** to use the larger of Width and Height as the long side of each image. With 1024 × 768 selected, a 2:1 source becomes 1024 × 512 and a portrait 1:2 source becomes 512 × 1024. Toolkit rounds both dimensions to Forge’s resolution step and keeps them at least 64 pixels. For batch jobs it uses each source’s dimensions before Forge rounds the input size.

The checkbox defaults to off. The img2img Width and Height sliders extend from the stock 2048 maximum to 4048 pixels. Other custom limits and txt2img are unchanged.

## Test grid API

When Forge runs with `--api`, clients can use `GET /sdapi/v1/test-grid-control` to check availability. Send a POST to the same endpoint with the active grid’s `task_id` and an `action` of `pause`, `resume`, `stop` or `status`. The ID must begin with `task(test-grid-` and match Forge’s current task. Other jobs return HTTP 409. Forge’s API authentication settings apply.

Pause takes effect at the next denoising callback. The returned `phase` changes from `pausing` to `paused` when the worker is waiting. This API is for test grid clients and does not add buttons to the gallery.

## Legacy extensions

Toolkit provides the old `modules.generation_parameters_copypaste` import through Forge Neo’s `modules.infotext_utils` when the original module is missing. Restart Forge after installing or disabling Toolkit so imports are refreshed.

## Installation

In Forge Neo, open **Extensions → Install from URL**, paste the following URL and click **Install**.

```text
https://github.com/a-l-e-x-d-s-9/forge-neo-toolkit.git
```

Alternatively, run this command from the Forge Neo root directory.

```sh
git clone https://github.com/a-l-e-x-d-s-9/forge-neo-toolkit.git extensions/forge-neo-toolkit
```

Restart Forge Neo after installation. Standard features require no additional packages or core edits. Experimental Anima decoding requires the optional hook described above. To disable the extension, use the Extensions tab and restart.

## Compatibility and testing

The settings and status panel were tested with Forge Neo `f8fb5427` and Gradio 4.40.0. Secondary GPU selection was also tested with Forge Neo `1619d0db`. Earlier grid and sizing tools were tested with Forge Neo `8b582a82` and Gradio 4.40.0. Run the component tests with Forge Neo’s Python from this directory using `python -m unittest discover -s tests`.

## License

[MIT](LICENSE). Forge Neo and its native scripts retain their own licenses.

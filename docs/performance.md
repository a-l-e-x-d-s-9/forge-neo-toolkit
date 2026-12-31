# Performance settings

Choose a starting point below, then open **Settings → Forge Neo Toolkit**. Apply settings before the next job. Restart Forge after installing or updating the extension and after changing GPU visibility. No other restart is needed for these settings.

## Starting points

| Hardware or workflow | Suggested configuration |
| --- | --- |
| One CUDA GPU | Leave secondary placement off. Krea 2 FP8 layer retention and compatible Hires text reuse can still help. |
| RTX 4060 Ti + RTX 2080 | Keep the 4060 Ti as Forge’s primary. Enable automatic encoder placement and start with 6 GiB available. Try Batch Prompt Encoding at 8. For Anima, enable the asynchronous decoder separately if the hook is installed. |
| Three or more CUDA devices | Select a GPU for each role. A GPU running diffusion or text encoding cannot run the asynchronous decoder. Choose Primary fallback if another GPU must stay free. |
| Shared workstation | Raise extra headroom and use Primary fallback with an explicit device. Headroom is an eligibility check, so it cannot reserve VRAM against another process. |
| Long batches with limited RAM | Lower the prompt cache budget and group limit. Enable latest-batch latents only if your scripts can discard older tensors. |
| CPU, no visible CUDA devices or unsupported models | Use standard Forge placement. Grid layout, on-demand grids and img2img sizing remain available. |

### Compatibility

| Feature | Supported workload | When Forge uses the standard path |
| --- | --- | --- |
| Secondary text encoding | Krea 2, BF16 MOSS, tensor-wise INT8 MOSS with Forge device placement support | Explicit launch flags, CPU, insufficient available memory or a disabled model |
| Background encoding | Compatible Krea 2 or MOSS txt2img with Batched Conditioning and separate CUDA devices | Reference inputs, Hires fix, refiner, singletons or incompatible prompt hooks |
| Automatic row sizing | Compatible stock and Toolkit X/Y/Z plots for Krea 2 and MOSS, with X varying fastest | Grouping disabled, an incompatible axis or an explicit API group size |
| [Krea 2 diffusion steps](../README.md#krea-2-diffusion-steps-experimental) | CUDA txt2img, SageAttention 2 for grouped queries, --fast-fp8 for plain and tensor-scaled E4M3 projections | Hires fix, references, refiners, partial loads, custom attention overrides or online weight patches |
| Krea 2 text reuse across steps | Matching text conditioning within a single txt2img sampling call, including individual grid cells | Hires fix, references, refiners, online LoRAs, partial loads, custom attention overrides or text inputs over 64 MiB |
| Grid embedding reuse | Krea 2 with background encoding, matching prompts and unchanged text encoder | Text encoder LoRAs, changes to encoding context or an exhausted cache |
| GPU layer retention | Fully loaded Krea 2 on CUDA, plain float8-e4m3fn and matching LoRA weight targets | Partial loads, on-the-fly patches or changed weight targets |
| Anima asynchronous VAE | [Optional Forge hook](../README.md#anima-asynchronous-vae-experimental), Full decoding, txt2img, batch size 1 and at least two iterations | Hires fix, X/Y/Z, tiling, explicit VAE placement, incompatible postprocessing or insufficient VRAM |

## GPU management

The default for secondary text encoding is off. Enabling it lets Toolkit choose among CUDA devices visible to the Forge process. Dropdowns display the CUDA index, hardware name and reported total GiB. Indices follow the launcher’s device order and can change when the launcher changes. Check **Toolkit status** after switching launchers. Explicit Forge device flags take precedence.

- **Automatic** selects the eligible secondary GPU with the most available memory. **Primary** keeps the text encoder with diffusion. Selecting a particular device still applies the memory checks.
- **Fallback** applies when an explicitly selected secondary is missing, unavailable or ineligible. Automatic checks other eligible GPUs. Primary uses normal Forge processing. With no suitable secondary, normal processing is always the fallback.
- **Minimum memory** for the encoder defaults to 6 GiB. The encoder’s own reusable weights count as available. The Anima minimum of 0 inherits this value. Give it a positive value to use an independent minimum. Toolkit compares the minimum with its workload estimate and adds extra headroom to the larger value.
- **Model optimizations** allow each eligible model separately. For INT8 MOSS, disable the toggle for never, use the default 1,572,864 pixels for large images, or set the threshold to 0 for all sizes. Device changes and the private FP16 decoder can change pixels for the same seed.

## Text and grid controls

Set Forge’s **Batch Prompt Encoding** above 1 to start grouping. The Toolkit group limit of 0 follows Forge or the job. A positive limit caps the size, including explicit requests. Automatic row matching uses the number of columns up to Forge’s 32-prompt maximum. For wider rows it uses equal subgroups where possible. For instance, a 14-column grid with a limit of 8 uses two groups of 7. This changes prompt preparation only. Image batch size stays unchanged.

Adaptive refill defaults to one third of the target. At 50% and a target of 12, Toolkit refills when six or fewer future iterations remain. Prompt cache size is a per-group CPU budget. A value of 0 leaves Forge’s own budget in place. Adjacent groups can coexist during refill.

## Diagnostics

Open **Toolkit status** and press **Refresh status** while generating or after completion. The panel shows the last observed devices, the effective prompt group, the reason for placement and counters for actual work. An enabled setting alone does not imply an optimization ran.

- Counts aggregate across the current Forge job, including grid cells. Prompt cache hits count requests served from grouped caches. A prompt may contain multiple components. Cross-row hits count requests using cache entries inherited from an earlier grid group. Other Forge caches can avoid requests entirely.
- Timers use elapsed host time without forcing GPU synchronization. Sampling can include model loading. Background encoding and VAE work can overlap sampling. Use elapsed time per image for comparisons. A dash means the call was not measured.
- The status snapshot lives in memory and contains no prompt or image data. Turn off collection under **Diagnostics** to disable measurements. The release button drops the idle private Anima decoder only. It refuses to run while generation holds the queue. PyTorch can retain reusable allocations after the decoder is released.

## API overrides

Read `GET /sdapi/v1/options` first to discover supported settings. Send only supported keys. This example requests a specific text encoder, keeps the primary as fallback and caps the group at 14.

```json
{
  "override_settings": {
    "forge_optimize_text_encoder_device": true,
    "neo_encoder_device": "cuda:1",
    "neo_gpu_fallback": "Primary",
    "neo_encoder_free_gib": 6,
    "neo_secondary_reserve_gib": 0,
    "neo_group_limit": 14,
    "neo_match_rows": true
  },
  "override_settings_restore_afterwards": true
}
```

| Section | Keys and defaults |
| --- | --- |
| GPU management | `forge_optimize_text_encoder_device=false`, `neo_encoder_device=Automatic`, `neo_gpu_fallback=Automatic`, `neo_encoder_free_gib=6`, `neo_secondary_reserve_gib=0` |
| Krea 2 diffusion steps | `neo_krea_gqa=true`, `neo_krea_fast_accum=true`, `neo_krea_fp8_reuse=true`, `neo_krea_positions=true` |
| Model optimizations | `neo_encoder_krea=true`, `neo_krea_step_cache=true`, `neo_encoder_bf16_moss=true`, `neo_encoder_large_moss=true`, `neo_moss_min_pixels=1572864`, `neo_hires_text=true` |
| Text encoding | `neo_background_encoding=true`, `neo_adaptive_prefetch=true`, `neo_group_limit=0`, `neo_refill_percent=33` |
| Grid optimizations | `neo_match_rows=true`, `neo_grid_resident=true`, `neo_grid_text=true` |
| Memory management | `neo_limit_latent_history=false`, `neo_cache_mib=0` |
| Experimental features | `neo_anima_async_vae=false`, `neo_vae_device=Automatic`, `neo_vae_free_gib=0`, `neo_keep_anima_vae=false` |
| Diagnostics | `neo_diagnostics=true` at Forge job start, before per-image overrides |

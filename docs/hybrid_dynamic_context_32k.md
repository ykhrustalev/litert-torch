# Hybrid Conv + Attention Dynamic Context Size Guide (2K to 32K)

This document summarizes the runtime and exporter changes, step-by-step reproduction instructions, and on-device verification results (Samsung Galaxy S26 Ultra / Qualcomm SM8850) for running hybrid short-conv + sliding-window + full-attention models (such as `LiquidAI/LFM3-1.7B`) with dynamic context lengths up to **32,768 tokens** across CPU, GPU, and Qualcomm NPU.

---

## 1. Architecture & Memory Scaling (`LiquidAI/LFM3-1.7B`)

- **Layers (24 total):** 13 short-conv (`conv_L_cache = 7`, `[1, 6, 2048]` state), 5 sliding-window attention (`sliding_window = 256`, `rope_theta = 10,000`), 6 full-attention (`num_heads = 16`, `num_kv_heads = 4`, `head_dim = 128`, `rope_theta = 1,000,000`, `partial_rotary_factor = 0.5`).
- **Trained RoPE horizon:** `max_position_embeddings = 262,144` (32K is well inside native trained context).
- **Theoretical KV cache growth:** Only the 6 full-attention layers scale with context length (`12 KB/token` fp16, `24 KB/token` fp32):
  - `2,048` tokens: `24 MB` fp16 / `48 MB` fp32
  - `4,096` tokens: `48 MB` fp16 / `96 MB` fp32
  - `32,768` tokens: `384 MB` fp16 / `768 MB` fp32
  - Sliding ring buffers (`256` slots) stay constant at `2.5 MB` fp16 (`5 MB` fp32); the 13 conv states stay constant at `0.31 MB` fp16.

---

## 2. Verified On-Device Results (Samsung Galaxy S26 Ultra, SM8850)

Measured with `litert_lm_advanced_main` (`--report_peak_memory_footprint=true`) against static `ekv2048` baselines. For 32K accuracy, we ran a **~28.6K-token two-needle recall prompt** placing `COBALT-LYNX-4091` near token 10 and `7384` near token 14,300.

| Backend | Mechanism & Flags | Workload | Init Total | Prefill (tok/s) | Decode (tok/s) | Peak Host RAM | Parity / Recall |
|---|---|---|---:|---:|---:|---:|---|
| **CPU** | Static `ekv2048` baseline (`4T`) | `p=256, d=100` | 1,972 ms | 560.0 | 32.65 | 2,228 MB | Baseline |
| **CPU** | `cpu_dyn` (`--prefill_chunk_size=256`, `4T`) | `p=256, d=100` (`max=2048`) | 2,000 ms | 701.5 (+25.3%) | 35.69 (+9.3%) | 2,246 MB | Exact greedy |
| **CPU** | `cpu_dyn` (`--prefill_chunk_size=256`, `4T`) | `p=2560, d=64` (`max=4096`) | 391 ms | 547.9 | 26.25 | 2,561 MB | Exact greedy |
| **CPU** | `cpu_dyn_32k` (`--prefill_chunk_size=256`, `4T`) | `p=8192, d=32` (`max=32768`) | 2,372 ms | 386.6 | 11.80 | 3,143 MB | - |
| **CPU** | `cpu_dyn_32k` (`--prefill_chunk_size=256`, `4T`) | `p=16384, d=32` (`max=32768`) | 347 ms (warm) | 233.3 | 5.42 | 4,402 MB | - |
| **CPU** | `cpu_dyn_32k` (`--prefill_chunk_size=256`, `4T`) | `p=30720, d=32` (`max=32768`) | 420 ms (warm) | 119.2 | 2.51 | 6,556 MB | **28.6K Needle PASS** |
| **GPU** | Static `ekv2048` baseline (Adreno OpenCL) | `p=256, d=100` | 4,543 ms | 732.2 | 29.56 | 1,013 MB | Baseline |
| **GPU** | `magic_4099` shrunk (`max=2048`) | `p=256, d=100` | 4,684 ms | 750.9 (+2.6%) | 29.72 (+0.5%) | 970 MB | Exact greedy |
| **GPU** | `magic_4099` expanded (`max=8192`) | `p=256, d=64` | 4,568 ms | 625.5 | 25.85 | 966 MB | Exact greedy |
| **GPU** | `magic_4099` expanded (`max=32768`) | `p=8192, d=32` | 6,461 ms | 357.5 | 16.61 | 1,216 MB | - |
| **GPU** | `magic_4099` expanded (`max=32768`) | `p=16384, d=32` | 3,428 ms | 341.3 | 13.22 | 1,248 MB | - |
| **GPU** | `magic_4099` expanded (`max=32768`) | `p=30720, d=32` | 2,898 ms | 314.2 | 16.61 | 1,244 MB | **28.6K Needle PASS** |
| **NPU** | Static `2048` baseline (`weight_only_wi8_afp32`, `2,078 MB`) | `p=256, d=100` | 1,225 ms | 604.1 | 21.49 | 373 / 1,952 MB accel | Baseline |
| **NPU** | 3-bucket `1024,2048,4096` (`2,156 MB`, +3.8%) | `p=256, d=100` (`1024` bucket) | 1,751 ms | 860.7 (+42.5%) | 22.66 (+5.4%) | 467 / 2,551 MB accel | Exact greedy |
| **NPU** | 3-bucket `1024,2048,4096` (`1024->2048`, switch 5.3 ms) | `p=1024, d=100` | 1,747 ms | 873.6 (+46.4%) | 21.09 (-0.7%) | 471 / 2,551 MB accel | 1.2K Needle PASS |
| **NPU** | 3-bucket `1024,2048,4096` (`1024->2048->4096`, switch 4.9+7.2 ms) | `p=2560, d=64` | 1,700 ms | 718.5 | 20.16 | 469 / 2,551 MB accel | 2.3K Needle PASS |
| **NPU** | 4-bucket `1024,4096,16384,32768` (`kv_block=2048`, `2,444 MB`) | Load test (`max=32768`) | - | - | - | - | QNN error `1002` (single context binary `2.03 GiB` > `2 GiB` cap; see Section 4.4) |

### Key Takeaways
- **GPU (`magic_4099` expanded to `32768`)** is the strongest 32K path today: one bundle covers `2K` to `32K` at nearly flat speed (`314.2 pp / 16.6 tg` at `p=30720`, `1.24 GB` peak host RAM) and passes 28.6K two-needle recall.
- **CPU (`cpu_dyn_32k`)** works functionally to 32K and passes 28.6K needle recall, but unfused FP32 attention (`256 x 30720 x 16` FP32 intermediates) and FP32 KV push peak host RAM to `6.56 GB` and slow decode to `2.51 tok/s` at 30K. Always pass `--prefill_chunk_size=256`.
- **Qualcomm SM8850 NPU** ships cleanly today with 3-bucket `1024,2048,4096` (`+42-46%` prefill, `+5.4%` decode at short context, `+3.8%` bundle size, `4.9-7.2 ms` switch). Scaling SM8850 NPU to 32K requires keeping the single QNN context binary below `2 GiB` (`2,147,483,648 B`), e.g. by using 4-bit weights (`a16w4` / `a8w4`, ~`1.2-1.3 GiB`) or 3 buckets (`1024, 8192, 32768`).

---

## 3. Code Changes Across Repositories

- **`LiteRT-LM` (`ykhrustalev/hybrid-npu-multi-context`):**
  - Skip fixed-shape conv state buffers (`kv_cache_c_*` / `TYPE_LINEAR_ATTENTION`) in `AllocateTextDecoderBuffers`, `DetermineMaxSequenceLengthStaticModel`, `DetectUsesRingbuffer`, and `ExtractKVCacheBufferInfoMap`.
  - Use each static group's nominal `context_size` in `BuildContextGroup`.
  - Allocate distinct KV/state buffers per static context group in `CreateStaticContextGroups` to avoid `QNN_MEM_ERROR_ALREADY_REGISTERED` (`8002`) when switching buckets on Qualcomm HTP.
  - Copy distinct identical-shape buffers with `sequence_axis == -1` byte-for-byte in `NpuKVCache::CopySingleKVCacheBuffer` while keeping aliased buffers a no-op.
- **`LiteRT-LM` (`ykhrustalev/hybrid-cpu-gpu-dynamic-context`):**
  - Resize dynamic `input_attn_mask_local` in `CreatePrefillInputBuffers` from `executor_metadata_` local KV sequence length + `sequence_length`.
  - Use exact input-name matching in `LlmLiteRtCompiledModelExecutorDynamic::Create` so decode allocates local masks cleanly.
  - Ignore `"local"` masks when scanning prime magic numbers in `MagicNumberConfigsHelper` (preventing prime ring-buffer mask widths like `257` from colliding with global `context_length`).
- **`litert-torch` (`ykhrustalev/dynamic-shape-tfl-logistic-and-ring-decode`):**
  - Register native `tfl::logistic` (`aten.sigmoid.default`) in `torch_tfl` so dynamic-shape graphs with sigmoid gates do not fall back to `jax_bridge`.
  - Keep ring-buffer sliding KV static under `enable_dynamic_shape=True`, mark prefill `local_mask` dim 3 dynamic (`ring_buffer_size + prefill_length_dim`), return updated ring slots on non-composite decode (`ring_buffer_return_updated`), and guard `SymInt` checks in `short_conv.py`.
- **`litert-torch` (`ykhrustalev/lfm3-dynamic-and-multi-context`):**
  - Sync `ExportableModuleConfig.cache_length = max(cache_lengths)` and pass `cache_lengths=[cache_len]` plus per-bucket `attention_kv_block_size` (`None` when `cache_len <= block_size`) in both `export_lib.py` multi-context loops.
  - Make `Lfm3Extension`'s `valid_mask_from_positions` and `Lfm3LiteRTShortConv.forward` guard-free under `SymInt` dynamic sequence lengths.

---

## 4. Step-by-Step Reproduction Instructions

### 4.1 CPU True Dynamic Context (up to 32K)
Export:
```bash
python -m litert_torch.generative.export_hf.export \
  --model=/path/to/LFM3-1.7B \
  --output_dir=/path/to/cpu_dyn_32k \
  --trust_remote_code=True \
  --enable_dynamic_shape=True \
  --apply_gpu_composites=False \
  --prefill_lengths=256 \
  --cache_length=32768 \
  --sliding_window_ring_buffer_size=256 \
  --quantization_recipe=dynamic_wi8_afp32 \
  --bundle_litert_lm=True
```
Run on device:
```bash
./litert_lm_advanced_main \
  --backend=cpu \
  --model_path=cpu_dyn_32k.litertlm \
  --num_cpu_threads=4 \
  --max_num_tokens=32768 \
  --prefill_chunk_size=256 \
  --benchmark=true \
  --benchmark_prefill_tokens=30720 \
  --benchmark_decode_tokens=32 \
  --report_peak_memory_footprint=true
```

### 4.2 GPU Magic-Number Dynamic Context (2K to 32K)
Export:
```bash
python -m litert_torch.generative.export_hf.export \
  --model=/path/to/LFM3-1.7B \
  --output_dir=/path/to/gpu_magic \
  --trust_remote_code=True \
  --enable_gpu_dynamic_cache=True \
  --apply_gpu_composites=False \
  --use_rope_composite=True \
  --prefill_lengths=256,64,16,4 \
  --cache_length=4096 \
  --sliding_window_ring_buffer_size=256 \
  --quantization_recipe=dynamic_wi8_afp32 \
  --bundle_litert_lm=True
```
Run on device (shrunk to 2K or expanded to 32K):
```bash
./litert_lm_advanced_main \
  --backend=gpu \
  --model_path=gpu_magic.litertlm \
  --max_num_tokens=32768 \
  --allow_context_length_expansion=true \
  --benchmark=true \
  --benchmark_prefill_tokens=30720 \
  --benchmark_decode_tokens=32 \
  --report_peak_memory_footprint=true
```

### 4.3 Qualcomm SM8850 NPU Multi-Context (`1024, 2048, 4096`)
Export with `split_cache=True`, `prefill_lengths=[128]`, `cache_lengths=[1024, 2048, 4096]`, `sliding_window_ring_buffer_size=256`, compile with `ApplyPlugin(..., soc_model="SM8850", qualcomm_optimization_level="O3", qualcomm_enable_weight_sharing="true", qualcomm_vtcm_size=4)`, bundle, and run:
```bash
LD_LIBRARY_PATH=/data/local/tmp/qnn_sm8850 \
ADSP_LIBRARY_PATH="/data/local/tmp/qnn_sm8850;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp" \
./litert_lm_advanced_main \
  --backend=npu \
  --litert_dispatch_lib_dir=/data/local/tmp/qnn_sm8850 \
  --model_path=LFM3-1.7B_Qualcomm_SM8850.litertlm \
  --max_num_tokens=4096 \
  --benchmark=true --benchmark_prefill_tokens=2560 --benchmark_decode_tokens=64
```

### 4.4 Qualcomm SM8850 NPU 32K Notes (`1024, 4096, 16384, 32768`)
- Exporting 4 buckets up to `32768` with `--attention_kv_block_size=2048` and compiling with QNN `-O3` (`qualcomm_enable_weight_sharing=true`, `qualcomm_vtcm_size=4`) succeeded (`1,476` `FULLY_CONNECTED` ops rewired, `2,175,801,392 B` compiled decoder, `2,444,238,768 B` bundle).
- Note: QNN `-O2` with `vtcm=8` failed graph sequencing on `lm_head` (`0x901000` > `0x800000` TCM) because `-O2` does not VTCM-tile it; `-O3` is required.
- Loading the `2.03 GiB` INT8 4-bucket context binary on SM8850 failed in `QnnContext_createFromBinary` with error `1002` because the single context binary (`2,175,717,376 B`) exceeded QNN's `2 GiB` (`2,147,483,648 B`) single-context limit by 28 MB. Using 4-bit weights (`a16w4` / `a8w4`, ~`1.2-1.3 GiB`) or 3 buckets (`1024, 8192, 32768`) keeps the context binary below `2 GiB`.

### 4.5 28.6K Needle-in-a-Haystack Verification
Generate a 420-paragraph (~28.6K tokens) prompt with two needles (`COBALT-LYNX-4091` near token 10, `7384` near token 14,300) and run with greedy sampling:
```bash
./litert_lm_advanced_main \
  --backend=gpu \
  --model_path=gpu_magic.litertlm \
  --max_num_tokens=32768 \
  --allow_context_length_expansion=true \
  --input_prompt_file=needle_28k.txt \
  --max_output_tokens=128 \
  --sampler_top_k=1 \
  --sampler_temperature=0.0
```

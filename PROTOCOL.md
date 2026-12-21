# KV Backend Capability Protocol

This fork carries the small seam an out-of-tree, compressed-KV attention
backend needs on top of upstream vLLM. Everything a backend can express
through upstream's own extension points lives in the plugin; this fork adds
only what upstream has no hook for.

The seam is **strictly additive** and **default-preserving**: every hook has
a default that reproduces upstream behaviour, and nothing activates unless a
plugin registers a backend or a KV-cache dtype. The reference consumer is the
Turbo Attention plugin (`tkv`, `--kv-cache-dtype tkv`); the seam itself holds
no TKV-specific knowledge beyond checking for a dynamically registered
`TURBO_ATTN` candidate in `platforms/cuda.py`.

Base: upstream **v0.35.0**.

---

## What upstream already provides (and the plugin uses directly)

| Need | Upstream extension point |
| --- | --- |
| Register custom KV-cache dtypes (`tkv`, `tkv-bypass`, `tkv-bf16`) | `@register_kv_cache_dtype(name)` + `KVCacheDTypeHandler` (`vllm/config/cache.py`) |
| Register a new backend enum member & class | `register_backend("TURBO_ATTN", "tkv.integrations.vllm.backend_class.TkvAttentionBackend")` (`vllm/v1/attention/backends/registry.py`) |
| Load the plugin in every process | `vllm.general_plugins` entry point |
| Pack the KV page (one head slot of the codec's slot bytes) | `AttentionBackend.customize_spec`, applied by the model runner to every layer's spec and by the hybrid block-size alignment |
| Page geometry the allocator reads | `AttentionSpec.num_heads` / `state_content_size_bytes` (`[B, H, N, C]` views, vllm#51718) |
| KV layout the kernels consume | `AttentionBackend.supported_kv_cache_layouts` |
| Single-type manager for a custom spec | `KVCacheSpecRegistry` (MRO lookup: a `FullAttentionSpec` subclass gets the full-attention manager) |

## The hooks this fork adds

### CUDA candidate registration — `vllm/platforms/cuda.py`

When a plugin dynamically registers `TURBO_ATTN` via
`register_backend("TURBO_ATTN", ...)`, `platforms/cuda.py` appends it to the
CUDA attention candidate list. It self-rejects every other KV-cache dtype via
`validate_configuration`; with the plugin absent the candidate list is
unchanged. Fixed-allocation KV sizing is also selected automatically in
`vllm/config/vllm.py` whenever `get_kv_cache_dtype_handler(cache_dtype)` is
present.

### Lifecycle hooks — `vllm/v1/attention/backend.py`, `vllm/v1/worker/gpu_worker.py`

Classmethods with no-op defaults. The worker dispatches each to every
backend in use (`_backends_in_use`: the attention groups' backends, falling
back to the user-selected one before the groups exist), in order, and aborts
on the first that raises (`_call_backend_hook`).

| Hook | Called from | Used for |
| --- | --- | --- |
| `on_model_loaded(worker, model)` | `Worker.load_model` | pre-flight checks, one-time o_proj fold, memory booking before profiling |
| `on_draft_model_loaded(worker, draft_model)` | `Worker.load_model`, when a model-based drafter exists | fold the drafter's own layers |
| `adjust_kv_budget(profiled_bytes, vllm_config)` | `Worker.determine_available_memory` | replace a non-positive profiled budget |
| `on_kv_cache_initialized(worker)` | `Worker.compile_or_warm_up_model`, before capture | bind composite regions, prefill prewarm, decode autotune |

`AttentionBackend.resolve_user_selected_backend(vllm_config)` resolves the
fallback backend class.

### MLA wrapping — `vllm/v1/attention/selector.py`

`AttentionBackend.wraps_mla_backend(base_mla_backend_cls)`. When the selected
(or, with no `--attention-backend`, the dtype-claiming plugin) backend
overrides it on an MLA model, the selector picks the MLA candidate with the
dtype gate lifted and returns the wrapper the hook builds around it. The
wrapper declares the plugin dtypes in its `supported_kv_cache_dtypes` and
packs its page through `customize_spec`.

### MLA chunked-context gather — `vllm/model_executor/layers/attention/mla_attention.py`

`MLACommonBaseImpl._get_gather_op()` returns the op the chunked-context
**prefill** uses to gather (and dequantize) cached latents; the default is
`ops.gather_and_maybe_dequant_cache` itself. A wrapper impl returns its own
op with the same signature to read a packed format.

### Fused pages — `vllm/v1/kv_cache_interface.py`, `vllm/v1/core/kv_cache_planning.py`

`KVCacheSpec.aggregated_layer_count` (default 1). A spec whose
`page_size_bytes` already sums N layers' per-layer pages (the TKV composite
spec for per-layer bit widths) returns N; the planner then reserves one page
per N layers in each block (`get_tensor_slots`) and gives every fused layer a
view of that same page. Without it the summed page is charged once per layer
and usable capacity drops N-fold.

### Separate state pool for hybrid models — `vllm/v1/core/`, `vllm/v1/worker/`

A hybrid model's O(1) recurrent layers (Mamba/GDN) hold a fixed number of
blocks per running request, never one per token. Upstream puts them in the
attention pool: every recurrent layer gets a tensor of `num_blocks` state
pages and its page is unified with the attention page, which spends most of
the KV budget on state no request can use (Qwen3.5-0.8B at 10 GB: 5,728
tokens shared vs 355,696 split; turbo-attn ATTRIBUTION §7.3).

The seam gives those groups their own pool when it is safe to
(`_mamba_pool_eligible`: fixed allocation, Mamba cache mode `none`/`align`, no HiSparse, no KV
connector, no context parallelism, no hidden-state layers):

- **Planning** (`kv_cache_planning.py`): the recurrent pages are not unified
  with attention (attention layers are unified among themselves); the state
  pool is sized `max_num_seqs * sum(per-request blocks per group) + 1` and,
  with a sampler-warmup reserve (`VLLM_SAMPLER_RESERVE_MIB`), comes off the
  budget before attention is planned, so auto-fit, the override and the
  admission check all see only the attention pool. The two pools are two
  regions of the one backing allocation, each laid out exactly as upstream
  lays out a shared pool (`_layout_kv_cache_tensors`), so groups within a
  pool still overlay each other and the pools never alias.
  `KVCacheConfig.mamba_pool_num_blocks` / `mamba_pool_offset`,
  `KVCacheTensor.num_blocks`.
- **Scheduler** (`kv_cache_coordinator.py`, `kv_cache_manager.py`): a second
  `BlockPool` for the recurrent groups; admission checks each pool against its
  own free blocks (watermark and reservations count main-pool blocks);
  events and usage cover both. Frees route by `KVCacheBlock.pool`, which
  upstream already does.
- **Worker** (`worker/utils.py`, `worker/gpu/*`): the two pools' block ids
  overlap, so CoW copies carry state-pool ids shifted past `num_blocks` and
  apply only to the caches in that pool's region; profiling dummy contexts
  and warmup number each pool's blocks separately.

---

## Sync workflow when moving to a new upstream release

1. Squash the carry (`git diff <old-tag> origin/main`) into one commit on the
   old tag and cherry-pick it onto the new tag (a 3-way merge against the
   real base).
2. Resolve conflicts with upstream's structure winning; re-apply the hook on
   top. Check each hunk against the table above: when upstream adds an
   extension point that covers a hook, move the capability into the plugin
   and drop the hook.
3. `pytest tests/config/test_kv_cache_dtype.py
   tests/v1/core/test_aggregated_layer_count.py tests/v1/core/test_mamba_pool.py
   tests/v1/attention/test_mla_wrapper_selection.py
   tests/v1/worker/test_gpu_worker.py -k hook` (CPU).
4. Bump the engine image base and COPY list in turbo-attn (`docker/Dockerfile`,
   `docker/PATCHES.md`; `scripts/ci/overlay_drift_guard.sh` checks the list),
   then let its engine-image pipeline build and GPU-validate the image.

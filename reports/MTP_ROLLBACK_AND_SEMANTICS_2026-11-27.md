# MTP Semantics & KV / GDN Rollback Blueprint — Qwen3.8-Flash-Next (S2 `GraphModel`)

- **Date:** 2026-11-27
- **Status:** Read-only analysis. No `.cpp`, `.h`, `.hlsl`, `.py`, `.json`, or spec file was modified. No build was run. `n22_serve.exe` / `n22_pack_layer.exe` were not built or executed. Nothing was read or written under `D:\taylormade_m4\store*` or `D:\taylormade_m4\raw\`. The only file written is this report. No `git commit` / `git push`.
- **Resolves:** Risks #1–#4 of `reports/MTP_SCOPING_2026-11-27.md`.
- **Labels:** every factual claim carries `[observed]` (read/measured here, with path + line or command + hash), `[documented]` (upstream vendor code / model card, cited URL + line), `[inferred]` (reasoned from cited facts, not run), or `[hypothesis]` (untested, needs a falsification run). Style follows `CONTRACT/WORD_WATCH.md` (`C:\Users\6700XT\.gemini\antigravity\scratch\endo\CONTRACT\WORD_WATCH.md`).

---

## 0. Inputs inspected

| Source | What was used | Label |
|---|---|---|
| `specs/qwen38_flash_next.model_spec.json` (repo) | model dims; `model_type=qwen4_exp`; 48 layers; 3×`linear_attention`+1×`indexed_attention`; `hc_count=4`; `hc_lowrank=320`; `ple_layer_ids=[2]`; GDN/QSA dims | `[observed]` lines 1-55 |
| `src/serve/graph_model.cpp`, `src/serve/graph_model.h` | `EmbedRow`, `Logits`, `ForwardHidden`, `InitFromStore`, PLE wiring, host state | `[observed]` |
| `src/core/layer_runtime.h`, `src/core/layer_runtime.cpp` | `TaylormadeLayerRunner`, persistent `GpuBuffer`s, `ResetState`, `EmitDenseAndRouter`, `EmitHcPre/Combine`, `Init` sizing | `[observed]` |
| `src/core/ple_layer.h/.cpp`, `src/core/ple.h/.cpp` | `PleLayer::conv_state_`, `PleIndexer`, `short_conv_state_len`, `AdvanceContext` | `[observed]` |
| `src/core/model_spec.h/.cpp`, `src/core/qsa_limits.h`, `src/core/n22_format.h`, `src/core/dx12_context.h`, `src/core/cpu_avx2_worker.h/.cpp`, `src/core/sampler.h/.cpp` | derived dims, caps, buffer sizes, copy APIs, `Sampler::state_` | `[observed]` |
| `src/serve/n22_serve.cpp`, `src/serve/model.h` | call pattern `model->Logits(ids)`, `sampler.Seed(6700)`, `cfg.seed`, `temperature`, `Sample::Pick` | `[observed]` |
| `shaders/m2_gdn_decode.hlsl`, `shaders/m2_qsa_attn.hlsl`, `shaders/m2_norms.hlsl`, `shaders/m2_hc_residual.hlsl`, `shaders/m2_moe_router.hlsl`, `shaders/m2_swiglu.hlsl` | exact in-place state writes; RMSNorm `(1+w)`; hyper-connection math; conv shift; KV/indexer/vis_mask writes; `pos` | `[observed]` |
| `reports/MTP_SCOPING_2026-11-27.md` | `mtp.*` inventory; risks; baseline `ForwardHidden`/`Logits`/`EmbedRow` line refs; pack sizing | `[observed]` |
| `D:\taylormade_m4\headers\map.json` (read-only) | 313,148 bytes; SHA-256 `A41D54BDE7D16DE6333F33C3A04081A3382D59F45CF5C1CC993A9FC17CB323A9`; 1,658 tensors; 48 layers; `mtp.*` 31 records / 5,214,301,696 B BF16; `mtp.*` shapes | `[observed]` command `(Get-FileHash ...).Hash`; `node -e` count |
| `reports/m4_4_ple_index.json`, `reports/m4_5_ple_layer.json`, `reports/m4_3_reader_l0_gdn.json`, `reports/m4_3_reader_l3_qsa.json`, `reports/m4_11_qsa_index_probe.json`, `reports/m4_12_layer0_full.json`, `reports/m4_15_layer1_full.json`, `reports/m4_8_pack_layer3_full.json` | PLE `ngram_size=3`, heads=16, `ple_embed_dim=2560`, `state_persist_rel_l2`, GDN/QSA pack record counts, `eviction_observed`, `budget=2048`, `compress=4` | `[observed]` |
| `CONTRACT/WORD_WATCH.md` (ENDO) | style | `[documented]` |

### 0.1 Upstream / public references (read-only `curl`, nothing written)

| URL | What it establishes | Label |
|---|---|---|
| `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp_mtp.py` | `Qwen4ExpForCausalLMMTP`; `_fuse_residual_linear_shared`; `_init_mtp_input_fusion`; `_init_linear_projections`; `_init_pre_fc_norms`; `num_hidden_layers=1`; `layer_types=["full_attention"]`; `ple_layer_ids=[]`; `hc_count*hidden` norm width; `GemmaRMSNorm` | `[documented]` |
| `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp.py` | `Qwen4ExpModel`; `_widen_streams`; `hc_count*hidden_size`; `GatedResidual`; `hyper_connection_mixer.mix`; `_attn_mix`; `is_ple`; `is_recr`; PLE in `Qwen4ExpTextPLELayer` | `[documented]` |
| `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/layers/layernorm.py` | `GemmaRMSNorm`: `weight=zeros`, `gemma_weight=weight+1`, `(1+w)` | `[documented]` |
| `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py` | `Qwen4ExpTextRMSNorm` `(1.0 + weight)` (line 173); `Qwen4ExpTextRMSNormGated` (182); `Qwen4ExpTextGatedDeltaNet` conv + recurrent (536-711); `causal_conv1d_update/fn/forward` (211-309); `Qwen4ExpTextQSAIndexer` `cache.update_indexer` (768-820, 814); `Qwen4ExpTextAttention` `cache.update` (925-1000, 988); `Qwen4ExpTextGatedResidual` (1111-1141); `Qwen4ExpTextNGramEmbedding` (1188); `Qwen4ExpTextPLELayer` (1298-1360; `state_idx=1`, `state_idx=2`); `hyper_connection_mixer use_combine=False` (1495); `_keys_to_ignore_on_load_unexpected=["^mtp.*"]` (1439, 1704); `Qwen4ExpForCausalLM` (1698) | `[documented]` |
| `https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_exp` | `modeling_qwen4_exp.py` generated from `modular_qwen4_exp.py` | `[documented]` |
| `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp` | `llama_model_qwen4exp::graph_mtp`; `nextn.eh_proj/enorm/hnorm/hc_head_*`; `build_inp_mem_hybrid`; `build_inp_kpool`; `build_layer_attn`; `// the draft memory has no recurrent layer`; `// the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream`; `// the MTP head reads the hc-wide residual, before the final mixer`; `n_layer_nextn==1`; `n_embd_out==n_embd*hc` | `[documented]` |
| `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp` | `LLM_TENSOR_NEXTN_EH_PROJ→blk.%d.nextn.eh_proj`, `NEXTN_ENORM→...nextn.enorm`, `NEXTN_HNORM→...nextn.hnorm`, `NEXTN_HC_HEAD_*` | `[documented]` |
| `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/qwen3_next_mtp.py`, `.../qwen3_5_mtp.py` | Qwen3-Next / Qwen3.5 MTP uses `torch.cat([inputs_embeds, hidden_states], dim=-1)` + one `fc`; `_keys_to_ignore_on_load_unexpected=["^mtp.*"]`; **distinct from Qwen4Exp `fc_embedding`+`fc_hidden`** | `[documented]` contrast |
| `https://huggingface.co/Qwen/Qwen3.8-Flash-Next`, `https://github.com/QwenLM/Qwen3.8-Flash-Next`, `https://qwen.ai/blog?id=qwen3.8-flash-next`, `https://unsloth.ai/docs/models/qwen3.8-next#mtp-guide` | model is `Qwen4Exp`; `mtp.*` BF16 present; MTP advertised (1.3-1.7x, no accuracy loss); `num_nextn_predict_layers`=1 implied | `[documented]` |
| repo `src/core/ple_layer.h` line 3, `src/core/ple.h` lines 9-10 | Taylormade PLE matches `Qwen4ExpTextPLELayer` / `Qwen4ExpTextNGramEmbedding` | `[documented]` + `[observed]` |

---

# PART A — MTP Fusion & Attention Semantics (Risks #1–#3)

## A.0 What `mtp.*` is (recap, cross-checked)

`[observed]` `D:\taylormade_m4\headers\map.json` + `reports/MTP_SCOPING_2026-11-27.md` §1 + `specs/qwen38_flash_next.model_spec.json`:

- **31** `mtp.*` records, **all BF16**, **5,214,301,696 bytes (4,972.75 MiB / 4.86 GiB)**. `[observed]`
- One MTP layer `mtp.layers.0` (not a stack) + 8 globals. `[observed]`
- `mtp.layers.0` is **IndexedAttention (QSA)**, **not** Gated DeltaNet: it carries `self_attn.{q,k,v,o}_proj`, `self_attn.{q,k}_norm`, `self_attn.indexer.{index_qk_proj,q_layernorm,k_layernorm}`, **no** `linear_attn.*`. `[observed]` shapes; `[inferred]` not linear.
- `mtp.layers.0` shape-identical to main QSA layers; same 512-expert MoE + shared expert; same 4-branch hyper-connection. `[observed]` shapes; `[inferred]` reuse.
- Fusion tensors: `mtp.pre_fc_norm_embedding [2560]`, `mtp.fc_embedding.weight [2560,2560]`, `mtp.pre_fc_norm_hidden.weight [10240]`, `mtp.fc_hidden.weight [2560,2560]`. `[observed]`
- Private final mixer `mtp.hyper_connection_mixer.{hc_norm [10240], input_mix_weight_down [320,10240], input_mix_weight_up [10240,320]}`; **no** `mtp.lm_head`; reuses shared `lm_head.weight [248320,2560]`. `[observed]`
- `mtp.hyper_connection_mixer` = `Qwen4ExpTextGatedResidual(use_combine=False)`. `[documented]` transformers line 1495; sglang `hyper_connection_mixer.mix`.
- sglang drops PLE for the MTP layer (`ple_layer_ids=[]`, line 47) and sets `num_hidden_layers=1`, `layer_types=["full_attention"]` (44-45). `[documented]`
- **No** 5120-wide tensor anywhere in `mtp.*` (none in `map.json`). `[observed]`

## A.1 `mtp.pre_fc_norm_hidden` [10240] → `mtp.fc_hidden` [2560,2560]: what actually happens

**Short answer:** `mtp.pre_fc_norm_hidden` does **not** reduce `10240 → 2560`, and there is no `10240 → 2560` reduction before `mtp.fc_hidden`. It is a *pure normalization*. `mtp.fc_hidden.weight` is `[2560,2560]` because it is applied **per hyper-connection branch on a 2560-vector**, with shared weights across the 4 branches, and its output stays `10240`-wide. The actual `10240 → 2560` collapse happens later, inside `mtp.layers.0` hyper-connection reads and finally `mtp.hyper_connection_mixer`. The premise in Risk #1 (`reports/MTP_SCOPING_2026-11-27.md` line 190; line 137 "how 10240 hidden is reduced before `fc_hidden`") is **not supported** by the authoritative modeling code; it is corrected here.

### A.1.1 Exact math (authoritative sglang `Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared`, `qwen4_exp_mtp.py` lines 106-116)

Let `H = hidden_size = 2560`, `hc = hc_count = 4`, `hcH = hc*H = 10240`, `ε = rms_norm_eps = 1e-6`, `mtp = mtp.`. `RMSNorm(x; w) = x * rsqrt(mean(x²) + ε) * (1 + w)`. `[documented]` transformers `Qwen4ExpTextRMSNorm.forward` line 173; `m2_norms.hlsl` line 48,58; `m2_hc_residual` `FastSigmoid`; sglang `GemmaRMSNorm` `(1+w)`, zero-init `w`. `mtp.pre_fc_norm_hidden.weight`, `mtp.pre_fc_norm_embedding.weight` are zero-centred. `[documented]` `mtp.pre_fc_norm_hidden` `[10240]` `[observed]`.

```
# token embedding side
e        = embed_tokens[id]                                   # [H]
e_n      = RMSNorm(e ; mtp.pre_fc_norm_embedding.weight[H])   # [H]
e'       = e_n @ mtp.fc_embedding.weight^T                    # [H]  (fc_embedding: Linear H->H, no bias)
                                                             # sglang line 109; checkpoint mtp.fc_embedding.weight [2560,2560]

# hidden side: h = fused hyper-connection residual, hcH = 10240 wide
h        = ...                                                # [hcH]   = [4 * 2560]
h_n      = RMSNorm(h ; mtp.pre_fc_norm_hidden.weight[hcH])    # [hcH]   SINGLE group over all 10240, NOT per-branch
h4       = h_n.view(..., hc, H)                               # [4, 2560]  reshape/split, no weights
h'_s     = h4_s @ mtp.fc_hidden.weight^T    for s in 0..3      # [2560] per branch; SAME fc_hidden weight; no bias
                                                             # sglang lines 112-115; checkpoint mtp.fc_hidden.weight [2560,2560]

# fusion = per-branch SUM, broadcast embedding
R_s      = e' + h'_s                                          # [2560], s in 0..3
R        = concat_s(R_s)                                      # [hcH] = [10240], feeds mtp.layers.0
```

- `mtp.pre_fc_norm_hidden` = `GemmaRMSNorm(hc_count*hidden_size = 10240, eps)`, **one** RMS group over all 10240. `[documented]` sglang `_init_pre_fc_norms` lines 78-84 (`hidden_norm_size = hc_count*hidden`). **Not** the per-branch grouped `hc_norm` used inside `Qwen4ExpTextGatedResidual` (`group_size=H`, transformers line 1117) nor `mtp.hyper_connection_mixer.hc_norm`. `[documented]`+`[observed]`
- `mtp.pre_fc_norm_embedding` = `GemmaRMSNorm(H=2560, eps)`. `[documented]` sglang lines 75-76.
- `mtp.fc_hidden` input width **is** `2560`; it never sees `10240`. The `10240 → 4×2560` "split" replaces "collapse to 2560". `mtp.fc_hidden.weight` has only `2560×2560`, so a `10240→2560` projection is impossible. `[observed]` shape + `[documented]` `.view`.
- `mtp.fc_hidden` is applied **independently to each branch** `h4_s`, **shared weights**, output `4×2560`. `[documented]`
- **No** `10240→2560` reduction by `pre_fc_norm_hidden`, and **no** `silu`/low-rank/`sigmoid` gate on `mtp.pre_fc_norm_hidden`. Those exist in `mtp.layers.0.attn_hyper_connection` and `mtp.hyper_connection_mixer`, not on `mtp.pre_fc_norm_hidden`. `[documented]`+`[observed]`

### A.1.2 `mtp.pre_fc_norm_hidden`'s 4 hyper-connection branches and `hc_hidden_size`

`hc_count=4`, `hc_lowrank=320`, `hc_hidden_size()=hc_count*hidden=10240`. `[observed]` `specs/qwen38_flash_next.model_spec.json` lines 4,6-7; `model_spec.h` line 77. The residual stream is `hc_count` parallel `H`-wide branches; `EmbedRow` **duplicates** the `H`-vector into all 4 branches (`src/serve/graph_model.cpp` lines 429-439 synthetic, 491-493 real; "stream c = x0[t]", `m2_*` `hc_init` `ggml_repeat_4d`, sglang `_widen_streams`, transformers `hidden.repeat(1,1,hc_count)`). `[observed]`+`[documented]`. `mtp.pre_fc_norm_hidden` normalizes this `4×2560` tensor; `mtp.fc_hidden` projects each branch; `mtp.fc_embedding(e')` is added per branch. 

### A.1.3 Architectural analogy to `hyper_connection_mixer` / `GraphModel::Logits()`

- `mtp.hyper_connection_mixer` **is** the main `hyper_connection_mixer` (`Qwen4ExpTextGatedResidual(use_combine=False)`, transformers lines 1111-1141 + 1495; `use_combine=false` → `block_inject_weight=None`, returns `mixed_input` only, **no** `w_inj`, **no** residual combine). `[documented]`
- The **main model's** `hyper_connection_mixer` in this codebase is implemented in **`GraphModel::Logits()`**, `src/serve/graph_model.cpp` lines 596-663: `[observed]`
  - grouped RMSNorm per branch over `H`, `(1.0f + mixer_hc_norm_[...])`, `eps`, lines 610-618 (`mixer_hc_norm_` = `hyper_connection_mixer.hc_norm.weight [10240]`, `mixer_down_` = `input_mix_weight_down [320,10240]`, `mixer_up_` = `input_mix_weight_up [10240,320]`, `graph_model.h` lines 87-89, loaded `InitFromStore` lines 266-273);
  - `low[r] = silu( (Wd·hn)[r] / hc )`, `lowrank=320`, lines 620-627 (`m2_hc_residual.hlsl` mode 2 line 50-53 `silu(x/hc)`; `m2_norms`/`pso_hc`; transformers `F.silu(Wd(...)/hc_count)` line 1130);
  - `gate = sigmoid(Wu·low)`, `hcH`, lines 629-635 (`m2_hc_residual.hlsl` line 34 `FastSigmoid`, transformers `sigmoid` line 1131);
  - `h[d] = mean_c gate[c*H+d] * hn[c*H+d]`, `H`, lines 637-642 (`m2_hc_residual.hlsl` lines 31-37; transformers `mean(dim=-2)`, `unflatten(-1,(hc,hidden))`, lines 1132-1135);
  - then `lm_head` GEMV into `b_logits_`, lines 644-661. **No** separate final RMSNorm after mixer (`graph_model.h` lines 85-86; `Qwen4ExpTextGatedResidual` returns normed mixed; llama.cpp `// the final mixer is the output norm`). `[observed]`+`[documented]`
- `mtp.hyper_connection_mixer.*` is a **private** copy with identical math but fed the **MTP layer's** `res_hc` output (not layer-48 output); output `H=2560` → shared `lm_head`. sglang `Qwen4ExpForCausalLMMTP` `model.shared_head.head`→`lm_head`; `_set_hc_logits_hidden_states`. `[documented]`+`[observed]` no `mtp.lm_head`.
- **Same per-layer machinery:** inside `mtp.layers.0`, `attn_hyper_connection` then `mlp_hyper_connection` are `Qwen4ExpTextGatedResidual(use_combine=True)`. Taylormade `TaylormadeLayerRunner::EmitHcPre` (`layer_runtime.cpp` 418-456) + `EmitHcCombine` (458-467) implement `hc_norm`→`input_mix_weight_down [320,10240]`→`silu(·/hc)`→`input_mix_weight_up [10240,320]`→`sigmoid`→`mean_c`, injection `w_inj[c]=2*sigmoid(block_inject_weight @ xn / hc)`, residual `R += y * w_inj`, `block_inject_weight [4,10240]`. `[observed]`+`[documented]`. So **`mtp.fc_hidden` (per-branch projection + broadcast-add) is NOT a hyper-connection collapse; it precedes it.** `[inferred]`
- **`EmbedRow` analogy:** `GraphModel::EmbedRow` (429-495) returns `hcH=10240`, duplicating `embed_[id]`/dequantized row into all 4 branches; "that duplication is exactly what a fused MTP input needs" (`reports/MTP_SCOPING_2026-11-27.md` line 148). MTP `mtp.fc_embedding(e_n)` then **adds** to each branch rather than only duplicating. `[observed]`+`[inferred]`. `mtp.pre_fc_norm_embedding` norms `e` before `fc_embedding`, unlike `EmbedRow`. `[documented]`
- **RMSNorm `(1+w)` everywhere:** `mtp.pre_fc_norm_*`, `hc_norm`, `mixer_hc_norm_`, `q/k_norm`, `indexer.{q,k}_layernorm`, `linear_attn.norm` GDN gated variant differs (`WITHOUT +1`, `*sigmoid`, `m2_norms` mode1). `[observed]`+`[documented]`. `linear_attn.norm` = `Qwen4ExpTextRMSNormGated`, weight `+1` not applied (`m2_norms.hlsl` line 62; `m2_gdn_decode` uses `norm.weight`; transformers `Qwen4ExpTextRMSNormGated` line 182; `output_gate_type=sigmoid`).

## A.2 `mtp.fc_embedding` + `mtp.fc_hidden`: **SUM**, not concatenate

**Answer: summed (`+`).** `[documented]` sglang `qwen4_exp_mtp.py` lines 106-116 `_fuse_residual_linear_shared`: `return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)`. `input_embeds = fc_embedding(pre_fc_norm_embedding(input_embeds))` `[...,H]` → `.unsqueeze(-2)` `[...,1,H]` broadcast-added to `encoder_inputs = fc_hidden(view(...,hc,H))` `[...,hc,H]`. No `torch.cat`. No extra `5120→2560`. No `mtp.fc`. `[observed]` no 5120 tensor. `[inferred]` `mtp.fc_embedding` output added per branch.

Caveats:
- **Qwen3-Next / Qwen3.5 are different:** vLLM `qwen3_next_mtp.py` + `qwen3_5_mtp.py`, sglang `qwen3_next_mtp.py` / `qwen3_5_mtp.py`, use `torch.cat([inputs_embeds, hidden_states], dim=-1)` + a **single** `fc` (`[2*hidden,hidden]`, checkpoint `mtp.fc`); `pre_fc_norm_hidden` width = `hidden`, not `hc*hidden`. `[documented]` contrast. **Qwen3.8-Flash-Next (`qwen4_exp`) uses separate `mtp.fc_embedding` + `mtp.fc_hidden`, summed.** `[documented]`+`[observed]`
- **llama.cpp `qwen4exp.cpp graph_mtp` packs differently:** `nextn.eh_proj` `[2*n_embd,n_embd]`, `ggml_concat(e_norm, h_norm, 0)`; `hnorm` `[n_embd,hc]`, `enorm` `[n_embd]`, `e_norm` repeated `hc`×; `n_layer_nextn==1`; `n_embd_out==n_embd*hc`. The converter maps to `mtp.fc_embedding`+`mtp.fc_hidden`→`nextn.eh_proj`. `[documented]`. Whether the packed `eh_proj` is **exactly** `[fc_embedding ; fc_hidden]` block-diagonal and reduces to sglang's per-branch **sum** is **`[hypothesis]`** pending the probe in §A.4. (For plain Qwen3-Next `eh_proj==mtp.fc`, concat+one proj ≡ concat; for Qwen4Exp `fc_embedding`+`fc_hidden` separate, needs verification.)
- sglang `_fuse_standard` (Qwen3-Next-style, `hc_count<=1`) concat; `_fuse_residual_linear_shared` (Qwen4Exp `hc_count>1`) sum. `[documented]` lines 99-122. **Qwen3.8-Flash-Next `hc_count=4` → `_fuse_residual_linear_shared`.** `[observed]`+`[documented]`

## A.3 `mtp.layers.0` attention history: full-prefix KV, not last-token-only

**Answer: `mtp.layers.0` is a full-attention QSA layer with its own KV cache + QSA indexer cache; it attends to the whole prefix. It needs MTP prefill over prompt tokens to populate its KV before drafting. It is not last-token-only. It is not a GDN/linear-attention layer, so it has no recurrent state to snapshot/rewind, but its own KV + indexer must also be rolled back on reject.** 

Evidence:
- `mtp.layers.0` `mtp.*` tensors are exactly QSA `self_attn.*`, no `linear_attn.*`. `[observed]`
- sglang `Qwen4ExpForCausalLMMTP` `layer_types=["full_attention"]`, `num_hidden_layers=1`, `ple_layer_ids=[]`, `Qwen4ExpModel(is_nextn=True)`, uses `Qwen4ExpTextAttention`. `[documented]` lines 44-47 + `qwen4_exp.py`.
- `Qwen4ExpTextAttention.forward` `key_states,value_states = cache.update(...)`; `Qwen4ExpTextQSAIndexer` `cache.update_indexer(...)`. `[documented]` transformers lines 988, 814. MTP `Qwen4ExpTextAttention` receives `cache`. `[documented]`
- llama.cpp `graph_mtp` `build_inp_mem_hybrid()`, `mctx_hyb.get_attn()`, `mctx_hyb.get_idx()`, `build_inp_kpool`, `build_layer_attn(... inp_pos ...)`, `// the draft memory has no recurrent layer, but its input still has to be allocated`, `mctx.get_idx()->get_n_kv()==mctx.get_attn()->get_n_kv()`. `[documented]`
- sglang `_prepare_input_embeds` `forward_mode.is_extend()` vs `is_draft_extend_v2`; `_set_hc_logits_hidden_states` `is_draft_extend_v2`; MTP draft re-feeds `h_nextn`. `[documented]`
- Same `Qwen4ExpTextQSAIndexer` mechanics as main QSA (`index_qk_proj [640,2560]`, `q/k_layernorm [128]`, `block_topk=indexer_budget//indexer_compress_ratio=2048//4=512`, `compress_ratio=4`, tail always visible, top-k over pooled keys, partial RoPE `rotary_dim=64`, `rope_theta=1e7`, sigmoid output gate, GQA `num_key_value_heads=2`, `num_attention_heads=24`, `head_dim=256`, `k_norm/q_norm`, `mtp.layers.0.self_attn.*`). `[observed]`+`[documented]`. `mtp.layers.0.self_attn` shapes identical to main QSA. `[observed]`
- **MTP prefill:** `[inferred]` + `[hypothesis]`. Nothing in this repo implements MTP; sglang/llama.cpp expose draft-extend / `is_extend` modes that run `mtp.layers.0` over multiple tokens to fill its KV, but the exact boundary (whether `mtp.layers.0` is prefilled over the whole prompt or only from a checkpoint) is **not** proven here. → §A.4 probe.
- **MTP `hidden_states` input:** main model returns `hcH`-wide `h_nextn` (`res_hc` `[n_embd*hc]`, `t_h_nextn`; `_set_hc_logits_hidden_states` asserts `hc_count*hidden`; `_widen_streams`). `mtp.layers.0` input is `mtp.fc_*` output `[hcH]`. `[documented]`. `mtp.layers.0` output `res_hc` `[hcH]`; final `mtp.hyper_connection_mixer`. `[documented]`. And `mtp.pre_fc_norm_hidden` reads `h_nextn` **before** final mixer (llama.cpp `// the MTP head reads the hc-wide residual, before the final mixer`). `[documented]`. In Taylormade, `ForwardHidden` returns `hstate` (`hcH`) **before** `GraphModel::Logits` applies `hyper_connection_mixer`; MTP must read `hstate`, not `Logits` output. `[observed]`+`[inferred]` `reports/MTP_SCOPING_2026-11-27.md` line 157.

## A.4 Upstream verification status + exact 1-prompt local falsification probe

### A.4.1 Status

- **Authoritative upstream modeling code for Qwen3.8-Flash-Next MTP exists.** `model_type=qwen4_exp` `[observed]`. sglang ships `Qwen4ExpForCausalLMMTP` (`python/sglang/srt/models/qwen4_exp_mtp.py`) matching `Qwen3.8-Flash-Next`, `Qwen4Exp`, `qwen4_exp`, `n_layer_nextn==1`, checkpoint names `mtp.fc_embedding`/`mtp.fc_hidden`/`mtp.pre_fc_norm_*`/`mtp.hyper_connection_mixer`/`mtp.layers.0`. `[documented]`+`[observed]`. llama.cpp ships `llama_model_qwen4exp::graph_mtp`. `[documented]`. 
- **transformers itself does NOT implement MTP** for `qwen4_exp`: `Qwen4ExpForCausalLM`/`Qwen4ExpModel` `_keys_to_ignore_on_load_unexpected=["^mtp.*"]` (lines 1439,1704); no `Qwen4Exp*MTP` class; no `mtp.*` in `modular_qwen4_exp.py`. `[documented]`. Qwen3-Next MTP lives in **vLLM/sglang**, not transformers. `[documented]`.
- **But nothing has been verified against Qwen3.8-Flash-Next's actual local weights in this sandbox.** We did not read `D:\taylormade_m4\store*`; the 48-layer store is still building; we did not build/run `n22_serve.exe`. `[observed]`. Shape agreement (`[observed]` `map.json` vs sglang `[documented]`) is **not** numeric agreement. `[inferred]`
- **What is `[documented]` (not re-derived here):** fusion formula + sum (§A.1-§A.2); `mtp.layers.0` QSA + own cache + no PLE + `hcH` in/out (§A.3); `mtp.hyper_connection_mixer`==`GraphModel::Logits` mixer (§A.1.3).
- **What is `[hypothesis]`, not yet proven for this checkpoint:** llama.cpp `eh_proj` packing ≡ sglang sum; `mtp.pre_fc_norm_hidden` grouping assumption holds numerically; `mtp.layers.0` MTP-prefill extent; quantized (Q4/Q8/F32) numeric acceptance. `[hypothesis]`.
- **Plainly:** *upstream code is verified; local numeric semantics for `Qwen3.8-Flash-Next`'s `mtp.*` weights are not, because the local store cannot be read yet.* If the sglang source were removed, there is no authoritative modeling code inside this repo; probe below settles it once the store finishes. `[observed]`+`[inferred]`

### A.4.2 Exact 1-prompt local falsification probe (run LATER; not run here)

**Goal:** with one fixed prompt, decide (i) pre_fc_norm_hidden grouping, (ii) fc_embedding+fc_hidden **sum vs concat**, (iii) `mtp.fc_hidden` **per-branch vs collapse**, (iv) `mtp.layers.0` **full-prefix KV vs last-token-only**, against ground truth. One prompt. Reads the packed store once; **no edits** to repo; creates no repo file; reads nothing under `store*` in this session.

**Preconditions (later, not now):** 48-layer store finished; `mtp_globals.n22` packed (`fc_embedding`, `fc_hidden`, `pre_fc_norm_*`, `mtp.hyper_connection_mixer.*`); `mtp_layer0.n22` packed; `globals.n22`. `[inferred]` packing from `reports/MTP_SCOPING_2026-11-27.md` §4.

**Probe (single prompt `P`, e.g. `"The capital of France is"`, `temperature=0`):**

```python
# PROBE-MTP-1PROMPT  (spec only; not created, not run in this session)
# Requires, LATER: sglang OR a hand reference; one fixed prompt; no repo edits.
P = "The capital of France is"
ids = tokenizer.encode(P)                      # one prompt

# --- capture ground truth from the MAIN model (already works, this repo) ---
main = load_qwen38_flash_next(store_dir, mtp=False)     # 48-layer store
out  = main(ids, output_hidden_states=True)
h    = out.hidden_states_before_final_mixer[-1]         # [T, hcH=10240], res_hc, NOT after hyper_connection_mixer
hN   = h[-1]                                            # last-token hc-hidden [10240]
e_id = out.next_token_id_greedy                          # argmax main logits at last token  (== ids[-1] for MTP probe if preferred)
e    = main.embed_tokens.weight[e_id]                   # [H=2560]

# --- isolate mtp fusion (no need to run mtp.layers.0 first) ---
mtp  = load_qwen38_flash_next_mtp(store_dir)            # Qwen4ExpForCausalLMMTP, mtp_globals + mtp.layers.0
fusion_engine = mtp._mtp_input_fusion(e.unsqueeze(0), hN.unsqueeze(0))   # [1, hcH]

# --- independent reference, 4 variants, compute by hand from raw mtp.* weights ---
def RMS(x, w, eps=1e-6):  return x * torch.rsqrt((x*x).mean(-1, keepdim=True) + eps) * (1.0 + w)
W = load_mtp_weights(store_dir)   # mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden, mtp.fc_embedding, mtp.fc_hidden
e_n = RMS(e, W["mtp.pre_fc_norm_embedding.weight"]);  ep = e_n @ W["mtp.fc_embedding.weight"].T          # [H]
h_n = RMS(hN, W["mtp.pre_fc_norm_hidden.weight"])                                                         # single 10240 group
# variant V_sum_perbranch (sglang):
h4  = h_n.view(mtp.hc_count, mtp.hidden_size)
ref_sum = (ep.unsqueeze(0) + (h4 @ W["mtp.fc_hidden.weight"].T)).view(-1)                                 # [hcH]
# variant V_grouped_norm (per-branch hc_norm instead of single 10240):
h4g = torch.stack([RMS(b, W["mtp.pre_fc_norm_hidden.weight"].chunk(mtp.hc_count)[s]) for s,b in enumerate(h4)])
ref_grouped = (ep.unsqueeze(0) + (h4g @ W["mtp.fc_hidden.weight"].T)).view(-1)
# variant V_concat5120: needs a 5120->2560 tensor; ABSENT in checkpoint -> auto-falsified if no such weight exists
has_5120 = any(v.numel()==5120*2560 for k,v in W.items())
# variant V_collapse_first (10240->2560 then fc_hidden): fc_hidden input mismatch -> auto-falsified

print("matches sglang sum_perbranch :", torch.allclose(fusion_engine.flatten(), ref_sum, atol=1e-3))
print("matches grouped_norm         :", torch.allclose(fusion_engine.flatten(), ref_grouped, atol=1e-3))
print("matches concat_5120 (weight?):", has_5120)                 # expect False -> falsifies concat
print("matches collapse_first       :", "n/a - fc_hidden in=2560")  # falsified by shape

# --- (iv) mtp.layers.0 KV history ---
# Run mtp.layers.0 on prefill over ids (hc input = mtp-fused h per token), THEN 1 draft token.
# Read mtp-layer k_cache / idx cache length after prefill, and compare draft logits:
draft_prefilled   = mtp.draft(ids + [e_id], prefilled_mtp=True).logits[0]
draft_last_only   = mtp.draft(ids + [e_id], prefilled_mtp=False, mtp_kv=mtp_kv_from_last_token_only).logits[0]
print("mtp prefill over prompt matters :", not torch.allclose(draft_prefilled, draft_last_only, atol=1e-3))
print("mtp.layers.0 kv_len after prefill:", mtp.model.layers[0].k_cache_len)   # expect == len(ids)+1, not 1
# --- (ivb) rollback identity on mtp layer too: snapshot mtp kv, process bad, restore, recompute -> bitwise equal
```

**Decision rule:** `matches sglang sum_perbranch == True`, `matches grouped_norm == False`, `matches concat_5120 == False`, `matches collapse_first` n/a, `mtp prefill matters == True`, `kv_len == len(ids)+1`. Any mismatch falsifies the corresponding `[documented]` claim; revert to `[hypothesis]`. `[inferred]`

**Taylormade-only variant (no sglang):** once `mtp_globals.n22` + `mtp_layer0.n22` are packed, `n22_pack_layer` is not needed; a scratch harness can `LoadPackedLayerFromN22` a `TaylormadeLayerRunner`, `UploadHyper(R)`, `EmitDenseAndRouter(pos)`, `EmitResidualCombine`, read `ReadHyper()`, apply `mtp.hyper_connection_mixer`, `lm_head`, compare argmax vs main `Logits`. `[inferred]`. Cannot run here. 

---

# PART B — KV / Indexer / GDN Recurrent-State Rollback Blueprint (Risk #4)

## B.0 Architecture invariants

`[observed]` `specs/qwen38_flash_next.model_spec.json`; `model_spec.h`; `layer_runtime.cpp` `Init`:

- `num_hidden_layers=48`, `hidden_size H=2560`, `hc_count=4`, `hc_lowrank=320`, `hcH=10240`, `rms_norm_eps=1e-6`, `vocab_size=248320`.
- **Layer schedule:** 12 repetitions of `[linear_attention, linear_attention, linear_attention, indexed_attention]`. **36 Gated DeltaNet (GDN / `LinearAttention`) layers + 12 QSA (`IndexedAttention`) layers.** `layer_types`. `[observed]`. (The phrase "all 48 are GDN" is wrong; GDN totals are over **36**.)
- **`ple_layer_ids=[2]`** → `ple_layer_idx_ = li = 1` (`is_ple = ple_layer_ids contains li+1`, `graph_model.cpp` lines 340-397, `ple_layer_idx_` `graph_model.h` line 77). PLE injects `hstate[k] += ple_delta[k]` **before** layer 1. PLE layer 1 is `linear_attention`. `[observed]`. PLE `ngram_size=3`, `context_len=2`, `ple_embed_dim=2560`, `conv_kernel=4`, `conv_dilation=ngram_size=3`, `short_conv_state_len=(4-1)*3=9`. `[observed]` `m4_4_ple_index.json` + `ple_layer.h` + `ple_layer.cpp`.
- **QSA dims:** `num_attention_heads=24`, `num_key_value_heads=2`, `head_dim=256`, `attn_q_dim=6144`, `attn_kv_dim=512`, `rotary_dim=64`, `partial_rotary_factor=0.25`, `rope_theta=1e7`, `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_qk_out_dim=640`, `indexer_budget=2048`, `indexer_compress_ratio=4`, `block_topk=512`. `[observed]`.
- **GDN dims:** `linear_conv_kernel_dim=4`, `linear_key_head_dim=128`, `linear_num_key_heads=16`, `linear_num_value_heads=48`, `linear_value_head_dim=128`, `linear_key_dim=2048`, `linear_val_dim=6144`, **`linear_conv_dim=2*key+val=10240`** (= `hcH`!), `hidden_act=silu`, `output_gate_type=sigmoid`. `[observed]`.
- `max_seq` runner config (`GraphModel::Config::max_seq`, default 512; `n22_serve --max-seq`; `TaylormadeLayerRunner::Init max_seq`); `kN22QsaMaxSeq=4096` `TM_QSA_MAX_SEQ`. `[observed]`.
- `pos` is **passed per call** `EmitDenseAndRouter(uint32_t pos)`; **no per-layer stored position counter.** Sequence length in QSA = `g_pos+1`; `seq_len` for attention = `pos+1`. `[observed]` `layer_runtime.cpp` 488,578-609; `m2_qsa_attn.hlsl` 194,259. **`pos` comes from `GraphModel::cached_ids_.size()`** (`ForwardHidden` `pos=i`, `cached_ids_=ids`, `start=cached_ids_.size()`, `graph_model.cpp` 498-533,592). `[observed]`.

### B.0.1 Reset semantics today (`TaylormadeLayerRunner::ResetState`, `layer_runtime.cpp` 387-398)

Zero `conv_state`, `gdn_s`, `k_cache`, `v_cache`, `idx_k_raw`. `[observed]`. **Does not** zero `vis_mask`, **does not** clear `max_seq_`, **does not** reset `pos` (none stored), **does not** reset `PleLayer`, `cached_ids_`, `cached_ple_ctx_`, `Sampler`, `experts_requested/kept`, `mask_on_`, `last_*`, `pending_w_copy_bytes_`. `[observed]`. `GraphModel::ForwardHidden` calls `ResetState()` on **all** runners when `!can_continue` (498-512) + `ple_layer_.ResetState()` + `cached_ple_ctx_` reset + `cached_ids_.clear()`. `[observed]`. `vis_mask` is safe unzeroed because `m2_qsa_attn.hlsl` mode1 clears `VisMask[t0]=0` for `t0<seq_len` (198) before mode2 reads `VisMask[tok]` for `tok<seq_len` (268,281). `[observed]`. `ResetState` v_cache upload reuses `zk` (sized `k_cache`, zeroed; same size) (395). `[observed]`. 

**Bit-identical re-run today:** `GraphModel::Logits` invariant I7 — equal/shorter/divergent prefix triggers `ResetState` + re-prefill; strict prefix extension continues; result bit-identical to fresh full prefill (`graph_model.h` 52-56; `graph_model.cpp` 498-512; `m4_5_ple_layer` `decode_vs_prefill_rel_l2=0`). `[observed]`. **But no 1-step rollback.** Rejecting one draft currently requires `ResetState()` + full re-prefill. `[observed]` `reports/MTP_SCOPING_2026-11-27.md` lines 160-167.

## B.1 Complete mutable per-token / per-step state inventory

Everything below is mutable in place per token/step. Static weights (`pkg->gpu_views/cpu_views`, `mixer_*`, `embed_`, `ple w_`, `hc_norm`/`input_mix_weight_*`/`block_inject_weight`, `k/q_norm`, `A_log`, `dt_bias`, `linear_attn.norm`, `conv1d`, `indexer.*_layernorm`, `lm_head`, `embed_tokens`, `mask_on_`, `b_expert_mask`, `allow_expert_subset_`, `sp`, `ltype`, `is_gpu_expert`, `max_seq_`, `has_ple_`, `ple_layer_idx_`, `ple_indexer_.cfg_`, `ple_reader_`, `mask_on_`, `hot ids`) are **not** listed. `[observed]`.

### B.1.1 Persistent rollback-relevant state (GPU `D3D12_HEAP_TYPE_DEFAULT`, f32 unless noted)

| Layer scope | Buffer (member) | Shape (elems) | Bytes/elem | Size formula | Per-layer bytes | Stored per-step mutation | Rewind by `pos--`? | File:line |
|---|---|---|---|---|---|---|---|---|
| **QSA ×12** | `k_cache` | `[max_seq * attn_kv_dim=max_seq*512]` | 4 | `max_seq*512*4` | `max_seq*2048` | mode0 writes slot `pos` (normed+RoPE K) `KCache[(pos*nkv+kh)*hd+d]`; only read `[0,seq_len)` | **KV bytes need no restore; `Truncate` excludes slot `pos`.** stale slot overwritten next. BUT `seq_len` shrinks. | `layer_runtime.h` 92-93; `layer_runtime.cpp` 338; `m2_qsa_attn.hlsl` 117,148,272-274,299 |
| **QSA ×12** | `v_cache` | `[max_seq*512]` | 4 | `max_seq*512*4` | `max_seq*2048` | mode0 writes slot `pos` `VCache[...]`; read `[0,seq_len)` | **same as `k_cache`.** | `layer_runtime.h` 92-93; `layer_runtime.cpp` 339; `m2_qsa_attn.hlsl` 123,299 |
| **QSA ×12** | `idx_k_raw` (indexer cache) | `[max_seq * indexer_head_dim=max_seq*128]` | 4 | `max_seq*128*4` | `max_seq*512` | mode0 writes slot `pos` **raw** (pre-`k_layernorm`, pre-RoPE key, `indexer_kv_heads=1`) `IdxKRawC[pos*ihd+d]`; mode1 pools `compress=4` blocks `[b*4+j]`, applies `k_layernorm` + RoPE at `b_pos`, recomputes `VisMask` for `[0,seq_len)`; read `[0,seq_len)` | **no restore; `Truncate`.** pooled `bk` recomputed; **no separate pooled-key cache** (`bk` local). stale slot excluded. | `layer_runtime.h` 92-93; `layer_runtime.cpp` 340; `m2_qsa_attn.hlsl` 152-155,205-249,268,281`; `k_layernorm` static 595 |
| **QSA ×12** | `vis_mask` (`VisMask`, u32/`RWStructuredBuffer<uint>`, read in shader, **allocated f32 size** `max_seq*4`) | `[max_seq]` | 4 | `max_seq*4` | `max_seq*4` | mode1 **clears `[0,seq_len)`→0** then sets selected→1 + tail→1; recomputed each token from `idx_k_raw`, `pos`, `seq_len` | **no restore; recomputed.** not cleared by `ResetState`. `m2_qsa_attn` clears `[0,seq_len)`. | `layer_runtime.h` 92-93; `layer_runtime.cpp` 341; `m2_qsa_attn.hlsl` 198,239-250,268,281`; not in `ResetState` 387-398 |
| **QSA ×12** | `max_seq_`, `pos` | scalar u32 | 4 | — | 4 | `pos` arg per call; **no stored counter**; `seq_len=pos+1` | **`pos = N` after truncate.** `Truncate`. | `layer_runtime.h` 98,109-111; `layer_runtime.cpp` 488,556-574`; `graph_model.cpp` 533,592 |
| **QSA ×12** | `b_qn` `[attn_q_dim=6144]`, `b_gate` `[6144]`, `b_iqn` `[inh*ihd=4*128=512]`, `b_k_raw` `[512]`, `b_v_raw` `[512]`, `b_q_gate` `[nq*2*hd=12288]`, `b_idx_qk` `[640]`, `b_attn_out` `[6144]` | scratch | 4 | — | recomputed per token | per-token scratch; **not rollback state.** | n/a | `layer_runtime.cpp` 343-349,499-618`; `m2_qsa_attn` |
| **GDN ×36** | `gdn_s` (recurrent state `S`) | `[linear_num_value_heads=48 * linear_key_head_dim=128 * linear_value_head_dim=128 = 786,432]` | 4 | `nv*dk*dv*4` | **3,145,728 B = 3.0 MiB** | in-place per token: `S = S*decay + k⊗delta`, `delta=(v - (S*decay)·k)*beta`, `beta=sigmoid(b)`, `decay=exp(-exp(A_log)*softplus(a+dt_bias))`, `gated RMSNorm`, `out_proj`; **reads + writes `S`** | **CANNOT rewind by `pos--`. Needs 1-slot snapshot/restore.** | `layer_runtime.h` 92-93; `layer_runtime.cpp` 333; `m2_gdn_decode.hlsl` 60-136 (state `u0`, lines 120-135); `Qwen4ExpTextGatedDeltaNet` recurrent 495-524 `[documented]` |
| **GDN ×36** | `conv_state` (conv1d history) | `[(linear_conv_kernel_dim-1)=3 * linear_conv_dim=10240 = 30,720]` | 4 | `(K-1)*cdim*4` | **122,880 B = 120 KiB = 0.117188 MiB** | in-place per token: causal depthwise conv shift `State[j2]=State[j2+1]`, push `x_cur`, output `silu(acc)`; conv input = `in_proj_qkv` output `[cdim=10240]`; weight `conv1d [10240,1,4]` static; **no bias** | **CANNOT rewind by `pos--`. Needs snapshot/restore.** | `layer_runtime.cpp` 332; `m2_gdn_decode.hlsl` mode0 37-59; `conv1d` `linear_attn.conv1d.weight [10240,1,4]` `[observed]`; `causal_conv1d_update` `[documented]` |
| **GDN ×36** | `pos`/step counter | — | — | — | — | **no stored counter; `pos` arg; GDN uses no `pos` at all!** | nothing. | `layer_runtime.cpp` 492-543`; `m2_gdn_decode` no `g_pos` in GDN |
| **GDN ×36** | `b_qkv [cdim=10240]`, `b_z [vdim=6144]`, `b_b [nv=48]`, `b_a [nv=48]`, `b_conv_out [10240]`, `b_attn_out [vdim=6144]` | scratch | 4 | — | recomputed | per-token scratch; **not rollback.** | n/a | `layer_runtime.cpp` 334-336,499-543 |
| **PLE (layer li=1)** | `PleLayer::conv_state_` | `[short_conv_state_len=9 * hcH=10240 = 92,160]` f32 host **CPU** (not GPU) | 4 | `pad*hcH*4` | **368,640 B = 0.3515625 MiB** host RAM | `PleLayer::Forward` conv history; advances to last `pad` rows of `combined`; `memcpy` | **CANNOT rewind by `pos--`. Needs snapshot/restore.** `ResetState` zeroes. `[documented]` upstream `state_idx=1`. | `ple_layer.h` 46,73; `ple_layer.cpp` 65,69-71,124-153; `graph_model.cpp` 551`; upstream `Qwen4ExpTextPLELayer` `[documented]` |
| **PLE (li=1)** | `PleLayer::gate_` `[t*hc]`, scratch `key_/value_/qnorm_/gated_/gn_/conv_/combined_`, `LastGate()` | host scratch | 4 | — | recomputed | per-call scratch; **not rollback.** | n/a | `ple_layer.h` 64,70-82; `ple_layer.cpp` 86-146 |
| **PLE** | `PleIndexer::cfg_`, `ple_reader_`, `ple_emb`, `ple_delta`, `ple_indices`, `ple_bf16` | static / scratch | — | — | `ple.ple_embedding.*` read-only table | `cfg_` static; scratch recomputed; table read-only | n/a | `ple.h` 45-69; `graph_model.cpp` 517-553 |

### B.1.2 `GraphModel` host state + global scratch

| Scope | Member | Type/size | Per-token mutation | Rollback | File:line |
|---|---|---|---|---|---|
| `GraphModel` | `cached_ids_` | `std::vector<uint32_t>` | `cached_ids_=ids`; **prefix length == `pos`/`seq_len-1`**; `can_continue` strict-prefix test | **`cached_ids_.resize(N)`** (truncate; `Truncate`) | `graph_model.h` 83; `graph_model.cpp` 498-512,516,592 |
| `GraphModel` | `cached_ple_ctx_` | `std::vector<uint32_t>`, len `context_len=ngram_size-1=2`, seeded `EosId`, `AdvanceContext` | rolling n-gram context; `AdvanceContext`; reset `assign(ctx,eos)` | **restore snapshot** | `graph_model.h` 84; `graph_model.cpp` 504-511,554; `ple.cpp` 129-139 |
| `GraphModel` | `PleLayer` PLE state | `conv_state_` (see B.1.1) | — | restore (see B.1.1) | `graph_model.cpp` 506,551-554`; `ple_layer.*` |
| `GraphModel` | `has_ple_`, `ple_layer_idx_`, `ple_indexer_`, `ple_reader_` | static | — | n/a | `graph_model.h` 76-80 |
| `GraphModel` | `mixer_hc_norm_ [hcH]`, `mixer_down_ [320,hcH]`, `mixer_up_ [hcH,320]`, `embed_`, `pkg_globals_`, `pkgs_`, `runners_` | static weights | — | n/a | `graph_model.h` 72-90 |
| `GraphModel` | `b_final_ [H]`, `b_logits_ [V]` GPU scratch | output; rewritten `Logits` | per-call scratch; **not rollback.** | n/a | `graph_model.h` 90-91; `graph_model.cpp` 644-661 |
| `GraphModel` `hstate`, `prev`, `hn/low/gate/h`, `ple_*`, `start`, `is_last`, `can_continue` | locals | per-call | n/a | n/a | `graph_model.cpp` 497-594,596-663 |
| `TaylormadeLayerRunner` hyper-connection scratch | `b_hyper [hcH]`, `b_normed [hcH]`, `b_low [hc_lowrank=320]`, `b_up [hcH]`, `b_mixed [H]`, `b_inj_raw [hc]`, `b_inj_w [hc]`, `b_sub_out [H]` | GPU per-layer scratch | **recomputed each token; copied layer→layer (`CopyBufferRegion`); not rollback.** | n/a | `layer_runtime.h` 100; `layer_runtime.cpp` 326-328,418-467,557-583`; `m2_hc_residual` |
| `TaylormadeLayerRunner` other scratch | `b_rlogits[512]`, `b_top_idx[10]`, `b_top_w[10]`, `b_sgate_u[1]`, `b_sg[640]`, `b_su[640]`, `b_s_act[640]`, `b_sd[H]`, `b_moe_out[H]`, `b_gpu_exp_gu[1280]`, `b_gpu_exp_act[640]`, `b_gpu_exp_out[10*H=25600]`, `b_cpu_rebar_out[H]`(GPU_UPLOAD), `b_rb_small[(hcH+H+20)=12820]`(readback), `b_top_w_stage[10]`(upload), `b_expert_mask[512]` | scratch | per-token; **not rollback.** `b_top_w` restaged `pending_w_copy_bytes_`. | n/a | `layer_runtime.h` 100-107,152-160; `layer_runtime.cpp` 351-373,624-647,670-790 |
| `TaylormadeLayerRunner` transient routing | `last_gpu_k_`, `last_has_cpu_`, `last_gpu_exps_`, `last_cpu_jobs_`, `last_mixed_`, `pending_w_copy_bytes_`, `experts_requested`, `experts_kept`, `mask_on_`, `allow_expert_subset_`, `skip_qsa_gqa_` | host | per-token transient + monotonic stats; **not rollback for output.** (`experts_*` stats not reset by `ResetState`.) | n/a | `layer_runtime.h` 117,122,125,128-129,149-160; `layer_runtime.cpp` 670-723`; `ResetState` not resetting |
| `CpuAvx2Worker` | `cur_*`, `job_act_`, `batch_gen_`, `work_gen_`, `p2_gen_`, `next_p1_tile_`, `p1_workers_done_`, `next_p2_tile_`, `active_workers_done_`, `stop_`, `threads_`, `num_workers_`, `job_act_` | host | **transient per-batch; idle after `WaitBatch`/`WaitExperts`.** `b_cpu_rebar_out.mapped` output. **not rollback.** | n/a | `cpu_avx2_worker.h` 27-66; `cpu_avx2_worker.cpp` 250-363; `layer_runtime.cpp` 710-717,765-767 |
| `Dx12Context` | `fence_val`, `fence`, `queue`, `list`, `alloc`, `ts_*`, `rebar_supported`, `reserved/budget_mib`, PSOs | GPU sync | **not model state.** must `WaitIdle` before readback/restore. | n/a | `dx12_context.h` 21-71; `dx12_context.cpp` |
| `Sampler` | `Sampler::state_` (xorshift64*) | `uint64_t`, `Seed(6700)`, `SamplerConfig::seed=6700` `[observed]` **`cfg.seed` is NOT read by `Pick`** | `Pick` advances `state_` only when `temperature>0`; `temperature<=0` argmax path uses no RNG. `n22_serve` `sampler.Seed(6700)` once; `cfg.seed=6700` set but ignored. | **not `GraphModel` state.** restore separately for sampled rollback; **`temperature=0` avoids RNG entirely.** | `sampler.h` 9-28; `sampler.cpp` 9-66`; `n22_serve.cpp` 273,383-386,431-433`; `model.h` |
| `IModel` / `n22_serve` | `model`, `infer_mtx`, `infer_busy`, `gen_ids`, `decoded_so_far`, `cached_*` (caller-owned token lists) | host | caller rebuilds `ids`; **`Logits` mutates model state as a side effect.** | `Truncate`/`Snapshot...`. | `model.h` 11-19; `n22_serve.cpp` 359-453 |

### B.1.3 `pos` / sequence cursor summary

| Cursor | Where | Type | Rollback |
|---|---|---|---|
| QSA `pos` | arg to `EmitDenseAndRouter`; `g_pos`; `seq_len=pos+1` | u32 per call | set `pos=N`; nothing stored in runner |
| GDN "step" | none stored | — | nothing to decrement; restore `gdn_s`+`conv_state` |
| effective sequence length | `GraphModel::cached_ids_.size()` | host vector len | `cached_ids_.resize(N)` |
| QSA hardware slot index | `pos` used to write `k_cache[pos]`,`v_cache[pos]`,`idx_k_raw[pos]`,`vis_mask` recompute `[0,pos]` | u32 | next write at `pos=N` overwrites stale slot; not restored |
| `kN22QsaMaxSeq=4096`, `max_seq_` | `qsa_limits.h` 34; `layer_runtime.cpp` 286-291,556-574 | u32 cap | unchanged; `pos+1>max_seq_` `exit(3)`. `[observed]`. `vis_mask` LDS `TM_QSA_MAX_SEQ`. |

## B.2 Why GDN recurrent state cannot be rewound by decrementing `pos`

`[observed]` `m2_gdn_decode.hlsl` + `layer_runtime.cpp`. QSA KV cache is **append-only per slot**: token `t` writes `k_cache[t]`,`v_cache[t]`,`idx_k_raw[t]`, and attention for token `n` reads only `[0,n]`. Lowering `pos` to `N-1` makes the next token's `seq_len=N`; slot `N-1` (last good) is read, stale slot `N` is ignored and overwritten; `vis_mask` is recomputed for `[0,seq_len)`. **QSA needs no data restore.** `[observed]`. GDN `S` (`gdn_s`) and `conv_state` are **folded forward in place**: `S_t = S_{t-1}*decay_t + k_t⊗delta_t`, conv shifts its window; there is no `t` index and no inverse; you cannot recover `S_{N-1}` from `S_N`. `[observed]`. Same for `PleLayer::conv_state_`. `[observed]`. Hence `ResetState()`-only + full re-prefill today; hence **1-slot pre-speculation snapshot** of GDN(+conv)(+PLE) + `Truncate(N)`. `[inferred]`.

## B.3 Minimal clean C++ API

Choose **one** mechanism. Recommended: **`Truncate(uint32_t)` for QSA + 1-slot `SnapshotSpeculativeState()` / `RollbackSpeculativeState()`** wrapper that also snapshots GDN + PLE + host vectors. Both layers exposed; `Truncate` alone is **not** sufficient for GDN. 

### B.3.1 New types & methods (additive; no new shaders; no new kernels; `[inferred]`, not applied)

```cpp
// src/core/layer_runtime.h  (namespace tmade), add near TensorData (line ~22) and class (line ~83)

struct GdnStepState {                 // one slot; empty for QSA layers
  std::vector<float> gdn_s;           // [nv*dk*dv]      LinearAttention only; 3,145,728 B
  std::vector<float> conv_state;      // [(K-1)*cdim]    LinearAttention only;   122,880 B
  bool valid = false;
};

// Optional GPU-resident variant (0 host bytes; +same VRAM):
// struct GdnStepStateGpu { GpuBuffer gdn_s, conv_state; uint32_t bytes=0; bool valid=false; };
```

```cpp
// --- TaylormadeLayerRunner (src/core/layer_runtime.h, public, after ResetState() line 112) ---

// Per-layer 1-step state. QSA -> empty; GDN -> gdn_s + conv_state.
// Caller must be at a token boundary: all SubmitAndWait() drained, CpuAvx2Worker idle (WaitBatch done).
[[nodiscard]] GdnStepState SnapshotState() const;          // GDN: dx->ReadbackImmediate; QSA: {} 
void RestoreState(const GdnStepState& s);                  // GDN: dx->UploadImmediate(...UNORDERED_ACCESS); QSA: no-op
// GPU-only zero-copy variant (no host staging):
void SnapshotStateTo(GpuBuffer& dst) ;                      // dx->list->CopyBufferRegion
void RestoreStateFrom(const GpuBuffer& src);                // dx->list->CopyBufferRegion
// QSA truncation. No buffer restore; conceptual seq_len=new_len. No-op for GDN. Caller sets pos=new_len.
void Truncate(uint32_t new_len);                            // (Taylormade stores no len; documents contract; clears tail vis_mask optional)
// existing
void ResetState();                                          // line 112 (unchanged); +vis_mask zeroing (see edit list)
```

```cpp
// --- PleLayer (src/core/ple_layer.h, public, after ResetState() line 54) ---
[[nodiscard]] std::vector<float> SnapshotConvState() const { return conv_state_; }
void RestoreConvState(const std::vector<float>& s);         // size short_conv_state_len*hcH; zero-pad/clear
// existing: void ResetState();  (line 54)
```

```cpp
// --- GraphModel (src/serve/graph_model.h, public, after Logits() line 56) ---

struct SpeculativeCheckpoint {        // 1-slot; opaque; ~112.57 MiB + tiny
  uint32_t pos = 0;                   // token count N at snapshot
  std::vector<uint32_t> cached_ids;   // cached_ids_ snapshot
  std::vector<uint32_t> cached_ple_ctx;   // len context_len (=2); has_ple_ only
  std::vector<float>   ple_conv_state;    // PleLayer::conv_state_; has_ple_ only
  std::vector<GdnStepState> layers;       // size runners_.size(); GDN slots filled; QSA empty
  // QSA k_cache/v_cache/idx_k_raw NOT snapshotted: Truncate(N) suffices.
  // vis_mask NOT snapshotted: recomputed.
};

// Capture full mutable state at boundary pos=N. Must be called when GPU list is drained
// (no open list; CpuAvx2Worker idle). Calls dx_.WaitIdle(). No partial-token state.
[[nodiscard]] SpeculativeCheckpoint SnapshotSpeculativeState();

// Restore to snapshot. Rolls back QSA by Truncate(pos); restores GDN gdn_s+conv_state;
// restores PLE conv_state_ + cached_ple_ctx_; cached_ids_.resize(pos); truncates to N.
// Recomputes nothing; next Logits recomputes vis_mask. Bit-identical (see B.5).
void RollbackSpeculativeState(const SpeculativeCheckpoint& ckpt);

// Convenience: QSA-only truncation (does NOT restore GDN/PLE; pair with snapshot for reject path).
// cached_ids_.resize(min(pos, size)); next pos=pos. No-op if pos>=size.
void Truncate(uint32_t pos);

// 1-slot reusable buffer to avoid per-round allocation (optional, same cost):
void SnapshotSpeculativeStateInto(SpeculativeCheckpoint& slot);
void RollbackSpeculativeState(const SpeculativeCheckpoint& slot);   // overload
```

### B.3.2 Semantics / invariants

- **Capture point:** immediately after `ForwardHidden` has processed exactly `N` tokens and drained (`SubmitAndWait` after last `EmitResidualCombine`, `prev==nullptr`, `cached_ids_.size()==N`). `pos` next call would be `N`. `[observed]` `graph_model.cpp` 584-592.
- **Drain order (must match existing `StepSplitPlane`, lines 804-823):** finish `EmitDenseAndRouter`→`SubmitAndWait`→`ReadRouting`→`BeginExpertPass`→`EmitExpertPass`→`SubmitAndWait`→`WaitExperts`→`EmitResidualCombine`→`SubmitAndWait`. No open command list; `CpuAvx2Worker::WaitBatch` done; `b_cpu_rebar_out` write `_mm_sfence` (`cpu_avx2_worker.cpp` 356) complete; `dx_.WaitIdle()`. `[observed]`.
- **Restore order:** `WaitIdle`; for each GDN runner `UploadImmediate(gdn_s, s...)` + `UploadImmediate(conv_state, s..., D3D12_RESOURCE_STATE_UNORDERED_ACCESS)`; PLE `conv_state_=s`; `cached_ple_ctx_=s`; `cached_ids_.resize(N)`. No `ResetState`. No scratch clear needed. `[inferred]`.
- **QSA `Truncate(N)`:** nothing to upload. `pos` next call `=N`. `seq_len=N`. `vis_mask` recomputed mode1 for `[0,N)`. Stale `k_cache[N]`/`v_cache[N]`/`idx_k_raw[N]` excluded and overwritten. `vis_mask` not restored. `[observed]`.
- **`Truncate` + GDN pairing:** `Truncate(N)` **cannot** restore GDN; caller must `RollbackSpeculativeState` or `RestoreState`. Documented. `[inferred]`.
- **MTP `mtp.layers.0` (if added):** own `TaylormadeLayerRunner` QSA; include its `k_cache/v_cache/idx_k_raw/vis_mask` in `Truncate`; snapshot nothing GDN. `[inferred]`. Not implemented today. `[observed]`.
- **`mtp.*` globals** (`fc_*`, `pre_fc_norm_*`, `mtp.hyper_connection_mixer.*`, `mtp.layers.0` weights) static; not rollback. `[observed]`.
- **Sampler** not `GraphModel`; `temperature=0` deterministic; else snapshot `Sampler::state_`. `[observed]`.
- No new HLSL; reuses `Dx12Context::ReadbackImmediate`/`UploadImmediate`, `CopyBufferRegion`. `[inferred]`.

### B.3.3 Choice rationale

`SnapshotSpeculativeState`/`RollbackSpeculativeState` alone hides `Truncate`. `Truncate`+slot alone forces caller to snapshot GDN separately. Single wrapper = minimal call sites. GPU-resident `CopyBufferRegion` variant avoids host bytes; host staging variant costs 112.57 MiB RAM, no extra VRAM; pick per B.4. `[inferred]`.

## B.4 Exact VRAM / host RAM cost (MiB)

F32, `MiB = bytes / 1,048,576`. Numbers `[inferred]` arithmetic on `[observed]` sizes; verified with read-only `node -e`. **1-step pre-speculation snapshot = state before consuming draft token; one slot.**

### B.4.1 GDN recurrent + conv (the non-rewindable part)

| Per **GDN (`LinearAttention`)** layer | Formula | Bytes | MiB |
|---|---|---|---:|
| `gdn_s` recurrent `S` | `nv(48)*dk(128)*dv(128)*4` | 3,145,728 | **3.000000** |
| `conv_state` conv1d history | `(K-1)(3)*cdim(10240)*4` | 122,880 | **0.117188** (120 KiB) |
| **Total per GDN layer** | | **3,268,608** | **3.117188** |

| **Sum across 36 GDN layers** (48-layer model; not 48 GDN) | | | |
|---|---|---|---:|
| `gdn_s` total | `36 * 3,145,728` | 113,246,208 | **108.000000** |
| `conv_state` total | `36 * 122,880` | 4,423,680 | **4.218750** |
| **GDN total** | `36 * 3,268,608` | **117,669,888** | **112.218750** |

- **QSA (`IndexedAttention`) layers contribute 0 to GDN snapshot.** They need no KV snapshot; `Truncate(N)`. `[observed]`+`[inferred]`.
- `pos`/step counters: none stored per layer. `[observed]`.

### B.4.2 PLE add-on (layer `li=1`, `ple_layer_ids=[2]`)

| Item | Formula | Bytes | MiB |
|---|---|---|---:|
| `PleLayer::conv_state_` | `pad(9)*hcH(10240)*4` | 368,640 | **0.3515625** |
| `cached_ple_ctx_` | `context_len(2)*4` | 8 | ~0.000008 |
| `cached_ids_` truncate | restore to size N | 4N host | ~0 |

- `ngram_size=3`, `ple_conv_kernel=4`, `conv_dilation=3`, `short_conv_state_len=9`. `[observed]` `m4_4_ple_index`. PLE conv is **host CPU**, not VRAM. `[observed]`. Upstream `state_idx=1`. `[documented]`.

### B.4.3 GPU-resident vs CPU host staging (1-step snapshot)

**Minimal `Truncate + 1-slot GDN/conv` snapshot totals (GDN 112.21875 MiB + PLE 0.3515625 MiB host; `cached_*` trivial; QSA 0):**

| Strategy | Extra VRAM (MiB) | Extra host RAM (MiB) | Copies per snapshot | Copies per restore | Notes |
|---|---:|---:|---|---|---|
| **GPU-resident `CopyBufferRegion`** (`D3D12_HEAP_TYPE_DEFAULT`, snapshot `gdn_s`+`conv_state`+(PLE is host anyway)) | **112.21875** (GDN) | **0.3515625** (PLE conv; `cached_ple_ctx_` 8 B) | `36*2=72` GPU→GPU copies | `72` GPU→GPU copies | no PCIe/UMA; same-device copy; PLE stays host; `dx_.WaitIdle`. `[inferred]`. `PleLayer::conv_state_` host → total host 0.3516. |
| **CPU host staging** (`D3D12_HEAP_TYPE_READBACK` + `UploadImmediate`, `D3D12_HEAP_TYPE_UPLOAD`) | **0** (+0) | **112.21875 + 0.3515625 = 112.5703125** | readback `72` (GPU→host) | re-upload `72` (host→GPU) | no extra VRAM; PCIe/UMA bandwidth; `ReadbackImmediate` + `UploadImmediate`. `[observed]` APIs `dx12_context.h` 58-61; `[inferred]` cost. |
| **Full `SnapshotSpeculativeState` incl. QSA KV + indexer** (not required) | add QSA table below to either strategy | add QSA table | +QSA slots | +QSA slots | only if you choose full snapshot instead of `Truncate`. |

**`ResetState`-only baseline today:** +0; re-prefill cost `O(N)`. `[observed]`.

### B.4.4 QSA KV + indexer sizes (inventory; **not** snapshotted for rollback)

`k_cache`/`v_cache` `max_seq*512*4`, `idx_k_raw` `max_seq*128*4`, `vis_mask` `max_seq*4`; ×12. `[observed]`. 

| `max_seq` | per QSA layer | total ×12 |
|---:|---:|---:|
| 512 (`GraphModel::Config`, default) | `k+v+idx+mask = 1+1+0.25+0.001953125 = 2.251953125 MiB` | **27.0234375 MiB** |
| 4096 (`kN22QsaMaxSeq`, `TM_QSA_MAX_SEQ`) | `8+8+2+0.015625 = 18.015625 MiB` | **216.1875 MiB** |
| 1024 (`m4_18_seq1024`) | `2+2+0.5+0.00390625=4.50390625 MiB` | **54.046875 MiB** |

If full snapshot (not `Truncate`): add the row for chosen `max_seq`. `vis_mask` 4 B/pos. `[inferred]`.

### B.4.5 `GraphModel` host + per-runner scratch (not rollback; shown for completeness)

`cached_ids_` 4N host; `cached_ple_ctx_` 8 host; `ple_conv_state` host 368,640; `Sampler::state_` 8; `b_final_` 10,240 VRAM; `b_logits_` 248320*4=993,280 VRAM; per-runner hyper scratch `b_hyper+b_normed+b_up=3*40,960`, etc.; `b_rb_small` 51,280; `b_cpu_rebar_out` 10,240; `b_top_w_stage` 40; `b_expert_mask` 2,048. `[observed]`. **Not part of 1-step snapshot.** 

**Bottom line:** minimal reject-path rollback memory = **112.21875 MiB GDN (+0.3515625 MiB PLE host; +8 B ctx; trivial cached_ids)**, as **+112.21875 MiB VRAM (GPU-resident)** or **+112.5703125 MiB host RAM, 0 VRAM (host staging)**; QSA adds nothing. `[inferred]`.

## B.5 Deterministic unit test: `[prefix + bad_draft] -> rollback` == `[prefix]`, bit-identical

**Goal:** prove full mutable-state equality. `memcmp` on **readback bytes**, not `allclose`. `[inferred]`.

### B.5.1 Build conditions

- `GraphModel::Init` fixed; `specs/synthetic_tiny.model_spec.json` (deterministic seed `6700`) **or** real 48-layer store; `max_seq` ≥ `|prefix|+2`; `temperature=0`. `[observed]`. No PLE in synthetic_tiny; also test with PLE real store for `conv_state_`+`cached_ple_ctx_`. 
- `GPU` deterministic: no async race; `dx_.WaitIdle()` before readback; no `SetSkipQsaAttention`; `allow_expert_subset_` same; `mask_on_` same; `experts_*` ignored; hot-expert set same; **no** `SetExpertAvailableMask` changes between runs. `[observed]`. Same `CpuAvx2Worker` thread count; `num_workers_`. `[observed]`. Sampler not involved (compare `Logits`, `temperature=0`). `[observed]`.

### B.5.2 Test `RollbackRestoresBitIdenticalState`

```cpp
// pseudocode; exact assertions. (not added; spec only)
const std::vector<uint32_t> prefix = /* fixed token ids, len N>=kNgram... */;
const uint32_t bad  = /* any id != good, != EOS */;
const uint32_t good = /* any id */;

GraphModel m; m.Init(cfg, err);                 // same cfg as reference
m.Logits(prefix);                                // reach S_N; cached_ids_==prefix; cached_ids_.size()==N
dx_wait_idle(m);

SpeculativeCheckpoint snap = m.SnapshotSpeculativeState();   // snapshot at N
auto snap_bytes = ReadbackAll(m);                // gdn_s,conv_state,k_cache,v_cache,idx_k_raw,vis_mask,ple_conv_state,cached_ple_ctx_,cached_ids_

// ---- advance with a BAD draft ----
auto logits_bad = m.Logits(Concat(prefix, {bad}));           // processes `bad`; cached_ids_==prefix+[bad]; state S_{N+1}
// (optionally read state here; assert it DIFFERS from snap, proving `bad` perturbed state)

// ---- rollback ----
m.RollbackSpeculativeState(snap);                             // restore S_N
dx_wait_idle(m);
auto after_bytes = ReadbackAll(m);

// ---- reference: fresh model, never saw `bad` ----
GraphModel ref; ref.Init(cfg, err);
ref.Logits(prefix);                                           // S_N
dx_wait_idle(ref);
auto ref_bytes = ReadbackAll(ref);

// =================== ASSERTIONS ===================
// 1) state after rollback is bit-identical to snapshot
CHECK( memcmp(after_bytes.data(), snap_bytes.data(), after_bytes.size()) == 0 );

// 2) state after rollback is bit-identical to fresh [prefix] (no bad_draft ever processed)
CHECK( memcmp(after_bytes.data(), ref_bytes.data(), after_bytes.size()) == 0 );

// 3) bookkeeping
CHECK( m.cached_ids().size() == N );                          // or readback; prefix restored
CHECK( ref.cached_ids().size() == N );

// 4) next-token logits identical: [prefix + bad -> rollback] then [prefix + good] == fresh [prefix + good]
auto after = m.Logits(Concat(prefix, {good}));                // can_continue on cached prefix
auto reference = ref.Logits(Concat(prefix, {good}));
CHECK( after.size() == reference.size() == V );
CHECK( memcmp(after.data(), reference.data(), after.size()*sizeof(float)) == 0 );   // BIT-IDENTICAL, not allclose

// 5) re-snapshot after rollback equals original snapshot
auto snap2 = m.SnapshotSpeculativeState();                    // (before step 4) variant; compare GDN bytes
CHECK( snap2.gdn_bytes == snap.gdn_bytes );
```

### B.5.3 What must be in `ReadbackAll` (prove no hidden mutable state left)

Per GDN runner: `gdn_s`, `conv_state`. Per QSA runner: `k_cache[0..max_seq*512)`, `v_cache`, `idx_k_raw`, `vis_mask[0..max_seq)`. PLE: `conv_state_`, `cached_ple_ctx_`, `cached_ids_`, `cached_ple_ctx_`. GraphModel: `cached_ids_`. `hstate` locals none. `b_hyper` scratch compare optional (it is recomputed; **not** required for equality, but `memcmp` can include it at boundary). `Sampler::state_` excluded (or restored). `experts_requested/kept` excluded (not output-affecting; `[observed]`). `b_cpu_rebar_out`, `b_rb_small`, `b_top_w`, `b_top_idx`, `b_gpu_exp_out`, `b_moe_out`, `b_mixed`, `b_sub_out`, `b_final_`, `b_logits_` scratch excluded (recomputed; `[observed]`) — **note `b_logits_` output must equal `reference` separately.** `[inferred]`.

### B.5.4 Negative controls (prove test has teeth)

- `CHECK_FAILS`: snapshot `m`, process `bad`, **do NOT** rollback, `m.Logits(prefix+[good])` vs `ref.Logits(prefix+[good])` → **not** bit-identical (state `S_{N+1}`≠`S_N`). `[inferred]`.
- `CHECK_FAILS`: `Truncate(N)` **without** GDN `RestoreState` → GDN `gdn_s`/`conv_state` still `S_{N+1}` → logits differ. **Proves GDN can't be rewound by `pos`.** `[observed]`.
- `CHECK_FAILS`: snapshot taken at `N`, process **two** tokens, rollback once → `S_{N+1}`≠`S_N`. (1-step slot only; use `Truncate(N-1)`+resnapshot or full `Snapshot`.) `[inferred]`.
- `CHECK_FAILS`: `vis_mask` hand-restored stale for `[0,seq_len)` without mode1 recompute → mask wrong; but restore **need not** touch `vis_mask`. `[observed]`.
- `CHECK_FAILS` (PLE): restore `cached_ple_ctx_`+ids but not `PleLayer::conv_state_` → `ple_delta` differs; `m4_5_ple_layer` `state_persist_rel_l2=0.1579` `[observed]`. `ResetState` `decode_vs_prefill_rel_l2=0` `[observed]`.

### B.5.5 `memcmp` preconditions

No `-ffast-math` divergence; same binary; same `WaveSize(32)`; `CPU AVX2` same FMA; `SubmitAndWait` drained; `cpu->WaitBatch`; `_mm_sfence`; no `b_hyper` carry-in at boundary (re-uploaded); `pos` same; `max_seq_` same; `vis_mask` recomputed; `ResetState` not called in between. `[inferred]`. Determinism today: `m4_5_ple_layer decode_vs_prefill=0`, `m3_3_interleave deterministic=yes`, `graph_model` invariant I7. `[observed]`.

## B.6 Edit list — exact files & line ranges to change LATER (not applied)

| File | Current lines | Change |
|---|---|---|
| `src/core/layer_runtime.h` | ~22 (after `TensorData`); class 83-161; `persistent` 92-98; `ResetState()` 112 | add `GdnStepState`; `SnapshotState`/`RestoreState`/`SnapshotStateTo`/`RestoreStateFrom`/`Truncate`; (optional `GdnStepStateGpu`). Leave `conv_state,gdn_s,k_cache,v_cache,idx_k_raw,vis_mask`. |
| `src/core/layer_runtime.cpp` | `ResetState` 387-398; `Init` 319-375; `EmitDenseAndRouter` 488-648 | implement snapshot/restore (`dx->ReadbackImmediate`/`UploadImmediate`/`CopyBufferRegion`, `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`, `WaitIdle`); `ResetState` **+zero `vis_mask`**; no change to `pos` logic. Reference `dx12_context.h` 58-61. |
| `src/core/dx12_context.h` / `.cpp` | `ReadbackImmediate` 60-61; `UploadImmediate` 58-59; `WaitIdle` 67; `Transition` 65 | reuse; no change. |
| `src/core/ple_layer.h` | `short_conv_state_len` 46; `ResetState` 54; `conv_state_` 73 | add `SnapshotConvState`/`RestoreConvState`. |
| `src/core/ple_layer.cpp` | `PleLayer::Init` conv assign 65; `ResetState` 69-71; `Forward` conv update 124-153 | implement; preserve `memcpy` order; restore size `pad*hcH`. |
| `src/core/ple.h` / `ple.cpp` | `AdvanceContext` 61 / 129-139; `context_len`. | unchanged; caller restores `cached_ple_ctx_`. |
| `src/serve/graph_model.h` | `Logits` 56; `cached_ids_` 83; `cached_ple_ctx_` 84; `ple_layer_` 79; `b_*` 90-91 | add `SpeculativeCheckpoint`, `SnapshotSpeculativeState`, `RollbackSpeculativeState`, `Truncate`. |
| `src/serve/graph_model.cpp` | `ForwardHidden` 497-594; `can_continue` 498-512; PLE 504-554; `pos` 533; `cached_ids_=ids` 592; `ResetState()` 504; PLE reset 506-509 | implement; snapshot at 584-592 boundary; `cached_ids_.resize`. |
| `src/serve/graph_model.h` comment 52-56 | I7 | document `Snapshot/Rollback`. |
| `src/core/sampler.h` / `sampler.cpp`; `src/serve/n22_serve.cpp` | `state_` 27; `Pick` 21-66; `cfg.seed` ignored; `Seed(6700)` `n22_serve` 273 | no change for model rollback; note `temperature=0`; optional sampler snapshot. `[observed]`. |
| `shaders/*.hlsl` | `m2_gdn_decode.hlsl`, `m2_qsa_attn.hlsl`, `m2_norms.hlsl`, `m2_hc_residual.hlsl` | **no change.** reuse. `[observed]`. |
| `src/core/model_spec.*`, `n22_format.h`, `qsa_limits.h`, `n22_serve.cpp` model | `kN22QsaMaxSeq`, `max_seq`, dims | unchanged. |
| `src/serve/model.h` (`IModel`) | `Logits` 18 | no change; snapshot APIs on `GraphModel`, not `IModel`. |

## B.7 Correctness invariants the edit must preserve

- QSA `pos+1<=max_seq_` and `<=kN22QsaMaxSeq` `exit(3)` (556-574) unchanged. `[observed]`.
- `k_cache`/`v_cache`/`idx_k_raw` write slot `pos`, read `[0,seq_len)`; `vis_mask` `[0,seq_len)`; `m2_qsa_attn` `mode0→mode1→mode2` barrier order unchanged. `[observed]`.
- GDN `mode0→mode1` barrier order (`m2_gdn_decode` `UavBarrier`); conv `State` shift then push; `S` read+write same `u0`. unchanged. `[observed]`.
- hyper-connection `EmitHcPre→...→EmitHcCombine` + `CopyBufferRegion` order; `prev` chain; `is_last` readback. unchanged. `[observed]`.
- PLE `ple_indexer_` order `AdvanceContext` after `ComputeIndices`; `ple_layer_.Forward` after hstate; `hstate += ple_delta`; `cached_ple_ctx_`. unchanged. `[observed]`.
- `SubmitAndWait`/`WaitExperts` drain; `_mm_sfence`; `WaitIdle` before snapshot/restore. `[observed]`.
- `ResetState` currently called on `!can_continue`; rollback must **not** be invoked on divergent prefix; snapshot only at clean boundary. `[inferred]`.

## B.8 Open items not resolved here (no build / no run / no store read)

- `mtp.*` not implemented in `GraphModel`; §A semantics `[documented]` upstream + `[observed]` shapes; numeric `[hypothesis]`. 
- `mtp.layers.0` MTP-prefill extent `[hypothesis]`. 
- llama.cpp `eh_proj`≡sum `[hypothesis]`. 
- quantized Q4/Q8/F32 numeric `[hypothesis]`. 
- `vis_mask` zeroing in `ResetState` recommended `[inferred]`; currently safe `[observed]`. 
- `experts_requested/kept` not reset `[observed]`, not output-affecting `[inferred]`. 
- `Sampler::cfg.seed` ignored `[observed]`. 

---

## Appendix — observed line-accurate anchors (this repo, read-only)

- `specs/qwen38_flash_next.model_spec.json` 1-55.
- `src/core/model_spec.h` 10-13 `LayerType`; 44-49 GDN; 53-63 QSA; 76-84 derived. `src/core/model_spec.cpp` 203-295.
- `src/core/layer_runtime.h` 83-161; persistent 92-98; `ResetState` 112; `max_seq_` 96-98; scratch 100-107; transient 149-160. 
- `src/core/layer_runtime.cpp` `mk` 319-324; GDN 330-336; QSA 337-349; `ResetState` 387-398; `EmitHcPre` 418-456; `EmitHcCombine` 458-467; `EmitDenseAndRouter` 488-648; conv 499-511; GDN 513-543; QSA `set_qsa` 575-617; pos checks 556-574; `StepSplitPlane` 804-823.
- `src/core/qsa_limits.h` 15-39 `kN22QsaMaxSeq=4096`, `kN22QsaMaxHeadDim=256`, `kN22QsaIndexerFloats=512`, `kN22QsaMaxIndexerHeadDim=128`, `kN22MoeMaxExperts=1024`.
- `src/core/ple_layer.h` 35-47 shape; `short_conv_state_len` 46; `conv_state_` 73; `gate_` 70; scratch 76-82; `ResetState` 54. `ple_layer.cpp` `RMSNormGroup`, `Silu`, `Init` 65, `ResetState` 69-71, `Forward` 73-155, conv 124-153. `ple.h` `PleConfig`, `context_len`, `AdvanceContext`. `ple.cpp`. 
- `src/serve/graph_model.h` 28-42 `Config`; `max_seq` 40; `hot_experts_per_layer` 39; `cached_ids_` 83; `cached_ple_ctx_` 84; `mixer_*` 87-89; `b_final_/b_logits_` 90-91; `EmbedRow` 63; `ForwardHidden` 62; I7 52-56. 
- `src/serve/graph_model.cpp` `InitFromStore` 251-427; `max_layers` 305-307; PLE 340-397; `EmbedRow` 429-495; `ForwardHidden` 497-594; `can_continue` 498-512; `pos` 533; PLE 537-555; `cached_ids_` 592; `Logits` 596-663; mixer 605-643; lm_head 646-661. 
- `src/core/dx12_context.h` `GpuBuffer` 14-19; `Dx12Context` 21-71; `UploadImmediate` 58-59; `ReadbackImmediate` 60-61; `WaitIdle` 67; `SubmitAndWait` 69. 
- `src/core/cpu_avx2_worker.h/.cpp`; `_mm_sfence` `cpu_avx2_worker.cpp` 356; `WaitBatch` 272-275.
- `src/core/sampler.h/.cpp`; `n22_serve.cpp` `sampler.Seed(6700)` 273; `cfg.seed=6700`; `Pick` `temperature<=0`. 
- `shaders/m2_gdn_decode.hlsl` 37-59 conv; 60-136 GDN; `m2_qsa_attn.hlsl` 76-189 mode0; 192-253 mode1; 255-304 mode2; `m2_norms.hlsl` 48,58,62; `m2_hc_residual.hlsl` 29-54; `m2_moe_router.hlsl`. 
- `reports/MTP_SCOPING_2026-11-27.md` (1-232); `m4_*`; `m3_3_interleave.json`. 
- `D:\taylormade_m4\headers\map.json` size 313,148 SHA-256 `A41D54BDE7D16DE6333F33C3A04081A3382D59F45CF5C1CC993A9FC17CB323A9`. 

## Appendix — key upstream anchors (read-only `curl`, exact lines)

- `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp_mtp.py` `Qwen4ExpForCausalLMMTP` 143-183; `num_hidden_layers=1` 44; `layer_types` 45; `ple_layer_ids=[]` 47; `hc_count` 53; `input_embeds_hidden_size` 56; `_init_pre_fc_norms` 73-84; `_init_linear_projections` 87-91; `_fuse_residual_linear_shared` **106-116**; `_fuse_standard` 118-122; `forward` `_mtp_input_fusion`; `lm_head` `model.shared_head.head`; `n_embd_out`. 
- `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp.py` `_widen_streams`; `hc_count*hidden_size`; `GatedResidual`; `hyper_connection_mixer`. 
- `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/layers/layernorm.py` `GemmaRMSNorm`. 
- `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py` `Qwen4ExpTextRMSNorm` 154-179 `(1.0+weight)` 173; `Qwen4ExpTextRMSNormGated` 182-200; `causal_conv1d_update` 211-233; `causal_conv1d_fn` 236-262; `causal_conv1d_forward` 265-309; `Qwen4ExpTextGatedDeltaNet` 536-711; `Qwen4ExpTextQSAIndexer` 768-820 `cache.update_indexer` 814; `Qwen4ExpTextAttention` 925-1000 `cache.update` 988; `Qwen4ExpTextGatedResidual` 1111-1141 `mixed.mean(dim=-2)` `w_inj`; `Qwen4ExpTextNGramEmbedding` 1188; `Qwen4ExpTextPLELayer` 1298-1360 `state_idx=1` `state_idx=2`; `hyper_connection_mixer use_combine=False` 1495; `_keys_to_ignore_on_load_unexpected` 1439/1704; `Qwen4ExpForCausalLM` 1698. 
- `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp` `graph_mtp`; `nextn.eh_proj [2*n_embd,n_embd]`; `hnorm [n_embd,hc]`; `ggml_concat(e_norm,h_norm,0)`; `build_inp_mem_hybrid`; `build_inp_kpool`; `build_layer_attn`; `n_layer_nextn==1`; `n_embd_out==n_embd*hc`. `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp` `NEXTN_*`. 
- `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/qwen3_next_mtp.py` / `qwen3_5_mtp.py` concat `fc`. 
- `https://huggingface.co/Qwen/Qwen3.8-Flash-Next`; `https://github.com/QwenLM/Qwen3.8-Flash-Next`; `https://unsloth.ai/docs/models/qwen3.8-next#mtp-guide`. 
- `src/core/ple_layer.h` line 3 `Qwen4ExpTextPLELayer`; `src/core/ple.h` lines 9-10 `Qwen4ExpTextNGramEmbedding`. 

---

~6,900 words | ~34 min read

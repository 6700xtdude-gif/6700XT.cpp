# Mission: Implement MTP Draft Head & 1-Prompt Falsification Probe

## Context & Artifacts Available
- Model: Qwen/Qwen3.8-Flash-Next (48 layers + 1 MTP draft layer).
- Certified stores in `D:\taylormade_m4\store_d1`:
  - `globals.n22` (main model globals)
  - `layer0.n22` .. `layer47.n22` (48 layers)
  - `mtp_globals.n22` (7 records: `pre_fc_norm_embedding.weight`, `pre_fc_norm_hidden.weight`, `fc_embedding.weight`, `fc_hidden.weight`, `hyper_connection_mixer.hc_norm.weight`, `hyper_connection_mixer.input_mix_weight_down.weight`, `hyper_connection_mixer.input_mix_weight_up.weight`)
  - `mtp_layer0.n22` (1046 records, full QSA layer with MoE 512 experts, hot <= 386 Q4, cold > 386 Q3)
- Authoritative semantics: `reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md` §A.1-A.3.

## Requirements

### 1. `src/serve/graph_model.h`
Add MTP config, data members, and methods:
- In `GraphModel::Config`:
  - `bool enable_mtp = false;`
  - `std::string mtp_store_dir;` // defaults to store_dir if empty
  - `uint32_t mtp_hot_experts = 3;`
- In `GraphModel`:
  - `bool HasMtp() const { return has_mtp_; }`
  - `std::vector<float> DraftLogits(const std::vector<float>& last_hstate, uint32_t next_token_id, uint32_t pos);`
  - `uint32_t DraftToken(const std::vector<float>& last_hstate, uint32_t next_token_id, uint32_t pos);`
  - Member variables:
    - `bool has_mtp_ = false;`
    - `std::unique_ptr<TaylormadeLayerRunner> mtp_runner_;`
    - `std::vector<float> mtp_pre_fc_norm_embedding_;` // [2560]
    - `std::vector<float> mtp_pre_fc_norm_hidden_;`    // [10240]
    - `std::vector<float> mtp_fc_embedding_;`          // [2560 * 2560] dequantized F32
    - `std::vector<float> mtp_fc_hidden_;`             // [2560 * 2560] dequantized F32
    - `std::vector<float> mtp_mixer_hc_norm_;`         // [10240]
    - `std::vector<float> mtp_mixer_down_;`            // [320 * 10240]
    - `std::vector<float> mtp_mixer_up_;`              // [10240 * 320]
    - `N22Package pkg_mtp_globals_;`

### 2. `src/serve/graph_model.cpp`
1. In `InitFromStore`:
   - If `cfg.enable_mtp` (or if `mtp_globals.n22` and `mtp_layer0.n22` exist in store_dir):
     - Load `mtp_globals.n22` via `LoadN22File`.
     - Dequantize the 7 records:
       - `pre_fc_norm_embedding.weight` -> `mtp_pre_fc_norm_embedding_`
       - `pre_fc_norm_hidden.weight` -> `mtp_pre_fc_norm_hidden_`
       - `fc_embedding.weight` -> `mtp_fc_embedding_`
       - `fc_hidden.weight` -> `mtp_fc_hidden_`
       - `hyper_connection_mixer.hc_norm.weight` -> `mtp_mixer_hc_norm_`
       - `hyper_connection_mixer.input_mix_weight_down.weight` -> `mtp_mixer_down_`
       - `hyper_connection_mixer.input_mix_weight_up.weight` -> `mtp_mixer_up_`
     - Load `mtp_layer0.n22` into `mtp_runner_`:
       - Use `LoadPackedLayerFromN22(dx_, sp_, mtp_l0_path, hot_ids, pkg_mtp_l0, err)`.
       - Layer type is `LayerType::IndexedAttention`.
       - Call `mtp_runner_->Init(...)`.
       - Set `has_mtp_ = true`.
2. In `ResetState()` / `Truncate()`:
   - When resetting state, if `has_mtp_`, also call `mtp_runner_->ResetState()`.
   - When truncating, if `has_mtp_`, also call `mtp_runner_->Truncate(pos)`.
3. In `DraftLogits(last_hstate, next_token_id, pos)`:
   - Input:
     - `last_hstate`: [10240] floats (hyper-connection residual from the main model before final mixer).
     - `next_token_id`: token ID whose embedding feeds the MTP draft head.
     - `pos`: sequence position index.
   - Exact Math (§A.1.1):
     - `H = sp_.hidden_size = 2560`, `hc = sp_.hc_count = 4`, `hcH = 10240`.
     - `e = EmbedRow(next_token_id)` -> take first 2560 floats (token embedding).
     - `e_norm = RMSNorm(e, mtp_pre_fc_norm_embedding_)` where `RMSNorm(x, w) = x * rsqrt(mean(x^2) + eps) * (1.0 + w)`.
     - `e_proj = e_norm @ mtp_fc_embedding_^T` (size 2560; `fc_embedding` is [2560, 2560], row-major [out_features, in_features]).
     - `h_norm = RMSNorm(last_hstate, mtp_pre_fc_norm_hidden_)` (SINGLE group over all 10240!).
     - For branch `s = 0..3`:
       - `hs = h_norm.data() + s * H`
       - `h_proj[s] = hs @ mtp_fc_hidden_^T` (size 2560; `fc_hidden` is [2560, 2560]).
       - `R[s * H + d] = e_proj[d] + h_proj[s][d]` (broadcast sum per branch!).
     - Run `mtp_runner_`:
       - `mtp_runner_->UploadHyper(R);`
       - `dx_.BeginList(); mtp_runner_->EmitDenseAndRouter(pos); dx_.SubmitAndWait();`
       - `RoutingInfo ri = mtp_runner_->ReadRouting();`
       - `mtp_runner_->BeginExpertPass(ri);`
       - `dx_.BeginList(); mtp_runner_->EmitExpertPass(); dx_.SubmitAndWait(); mtp_runner_->WaitExperts();`
       - `dx_.BeginList(); mtp_runner_->EmitResidualCombine(true); dx_.SubmitAndWait();`
       - `std::vector<float> mtp_hstate = mtp_runner_->ReadHyper();`
     - MTP Final Mixer (identical to Logits mixer, but using `mtp_mixer_*`):
       - grouped RMSNorm over each 2560 branch with `(1.0 + mtp_mixer_hc_norm_)`.
       - `low[r] = silu((mtp_mixer_down_ @ hn)[r] / hc)` [320].
       - `gate[i] = sigmoid((mtp_mixer_up_ @ low)[i])` [10240].
       - `h[d] = mean_s gate[s*H+d] * hn[s*H+d]` [2560].
     - Logits via `lm_head`:
       - Dispatch GEMV with `b_final_ = h` into `b_logits_`.
       - Read back `logits` [vocab_size = 151646].
       - Return `logits`.
4. In `DraftToken`:
   - Calls `DraftLogits`, finds `std::max_element`, returns `argmax`.

### 3. Falsification Probe: `src/bench/mtp_probe.cpp`
Build executable `n22_mtp_probe`:
- Initializes `GraphModel` from `D:\taylormade_m4\store_d1` with `enable_mtp = true`, `max_layers = 48`.
- Evaluates prompt `"What is the capital of France? Answer in one short sentence."`
- Step 1: Obtains main model next-token prediction `t1 = argmax(Logits(prompt))`.
- Step 2: Calls `DraftToken(last_hstate, t1, prompt_len)` to produce draft token `d1`.
- Step 3: Evaluates target model on `prompt + [t1]` to see what the target model actually predicts for token 2 (`t2_target = argmax(Logits(prompt + [t1]))`).
- Step 4: Compares `d1 == t2_target`:
  - If equal: prints `[mtp_probe] ACCEPT: draft token matches target model ground truth!`
  - If different: prints `[mtp_probe] REJECT: draft != target`, displays token strings for both.
- Prints execution times for draft pass vs full 48-layer pass.

### Invariants:
- Do NOT touch `specs/TAYLORMADE-QUANT-001/TEST_SPEC.md` or `TEST_SPEC_V2.md`.
- No hardcoded dims: use `sp_.hidden_size`, `sp_.hc_count`, `sp_.hc_hidden_size()`, `sp_.vocab_size`.
- Compile cleanly with MSVC / C++20 (`/W4 /permissive- /utf-8 /EHsc /arch:AVX2`).

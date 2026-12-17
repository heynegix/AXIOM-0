// AXIOM-0-Preview-8B / AXIOM-0 Production (UHD v125):
// Universal Tier-Sharded 9-Gram (8-Token Context) uint32 0-BP Memory Kernels
//
// Designed for 100% parity between Colab L4 Preview (18.25B logical bits = 2.00 GiB SSD)
// and Modal $30 B200+ Production (80B-128B logical bits = 10-16 GiB SSD):
//   - Single-tier shard build kernels (`sdm_add_tier125`, `sdm_count_tier125`) allow building
//     arbitrary 100B+ logical bit banks tier-by-tier within <= 8 GiB peak VRAM!
//   - Universal uint32 vocab (up to 16.7M tokens: 24-bit tok | 8-bit count).
//   - 4-Tier 9-Gram context chain: Tier 0=3g (2 tok), Tier 1=5g (4 tok), Tier 2=7g (6 tok), Tier 3=9g (8 tok).
//   - Strict Hierarchical Early-Exit Backoff (`order = {3, 2, 1, 0}`) + atomicCAS 1-bit overlay writes.
// Strictly NVRTC self-contained (ZERO external headers!). All scalar args 32-bit.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ uint32_t mix125(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ __forceinline__ int ctx_hashes_9g125(
    const uint32_t* toks, uint32_t ctx_end_excl, uint32_t hs[4]
) {
    if (ctx_end_excl < 2u) return 0;
    uint32_t t0 = toks[ctx_end_excl - 1u];
    uint32_t t1 = toks[ctx_end_excl - 2u];
    uint32_t h0 = mix125(mix125(t0 ^ 0x9e3779b9u) ^ mix125(t1 ^ 0x85ebca6bu));
    hs[0] = h0;
    int valid = 1;
    if (ctx_end_excl >= 4u) {
        uint32_t t2 = toks[ctx_end_excl - 3u];
        uint32_t t3 = toks[ctx_end_excl - 4u];
        uint32_t h1 = mix125(h0 ^ mix125(t2 ^ 0xc2b2ae35u) ^ mix125(t3 ^ 0x243f6a88u));
        hs[1] = h1;
        valid = 2;
        if (ctx_end_excl >= 6u) {
            uint32_t t4 = toks[ctx_end_excl - 5u];
            uint32_t t5 = toks[ctx_end_excl - 6u];
            uint32_t h2 = mix125(h1 ^ mix125(t4 ^ 0xa54ff53au) ^ mix125(t5 ^ 0x510e527fu));
            hs[2] = h2;
            valid = 3;
            if (ctx_end_excl >= 8u) {
                uint32_t t6 = toks[ctx_end_excl - 7u];
                uint32_t t7 = toks[ctx_end_excl - 8u];
                uint32_t h3 = mix125(h2 ^ mix125(t6 ^ 0x9b05688cu) ^ mix125(t7 ^ 0x1f83d9abu));
                hs[3] = h3;
                valid = 4;
            }
        }
    }
    return valid;
}

__device__ __forceinline__ float score_1bit_mem125(
    uint32_t h, uint32_t y, const uint32_t* mem,
    uint32_t words_per_grp, uint32_t k_words
) {
    uint32_t w_mask = words_per_grp - 1u;
    uint32_t seed_y = mix125(h ^ ((y + 1u) * 0x85ebca6bu));
    uint32_t blk_off = (k_words < words_per_grp) ? ((seed_y >> 16) & w_mask) : 0u;
    uint32_t bits_cur = seed_y;
    int agree = 0;
    int total_bits = (int)(k_words * 2u);
    for (uint32_t kw = 0u; kw < k_words; ++kw) {
        if ((kw & 15u) == 0u && kw > 0u) {
            bits_cur = mix125(seed_y ^ (kw * 0x9e3779b9u));
        }
        uint32_t b0 = (bits_cur >> ((kw & 15u) * 2u)) & 1u;
        uint32_t b1 = (bits_cur >> ((kw & 15u) * 2u + 1u)) & 1u;
        uint32_t wi = (blk_off + kw) & w_mask;
        uint32_t bit_idx = wi * 2u;
        uint32_t mw = mem[bit_idx >> 5];
        uint32_t mb0 = (mw >> (bit_idx & 31u)) & 1u;
        uint32_t mb1 = (mw >> ((bit_idx + 1u) & 31u)) & 1u;
        agree += (b0 == mb0) ? 1 : -1;
        agree += (b1 == mb1) ? 1 : -1;
    }
    return (float)agree / (float)total_bits;
}

// Kernel 1: Tier-sharded 16-bit x2 Abelian SDM accumulator (runs 1 tier at a time -> bounded VRAM for 100B+ bits!)
extern "C" __global__ void sdm_add_tier125(
    const uint32_t* toks, uint32_t* acc_tier, uint32_t* grp_cnt_tier,
    uint32_t n_toks, uint32_t g_mask, uint32_t words_per_grp, uint32_t k_words, int target_tier
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t w_mask = words_per_grp - 1u;
    uint32_t min_p = (uint32_t)((target_tier + 1) * 2);
    for (uint32_t p = min_p + tid; p < n_toks; p += stride) {
        uint32_t hs[4];
        int valid = ctx_hashes_9g125(toks, p, hs);
        if (target_tier >= valid) continue;
        uint32_t h = hs[target_tier];
        uint32_t grp = h & g_mask;
        atomicAdd(grp_cnt_tier + (int64_t)grp, 1u);
        uint32_t* base_ptr = acc_tier + (int64_t)grp * (int64_t)words_per_grp;
        uint32_t y = toks[p];
        uint32_t seed_y = mix125(h ^ ((y + 1u) * 0x85ebca6bu));
        uint32_t blk_off = (k_words < words_per_grp) ? ((seed_y >> 16) & w_mask) : 0u;
        uint32_t bits_cur = seed_y;
        for (uint32_t kw = 0u; kw < k_words; ++kw) {
            if ((kw & 15u) == 0u && kw > 0u) bits_cur = mix125(seed_y ^ (kw * 0x9e3779b9u));
            int32_t d0 = ((bits_cur >> ((kw & 15u) * 2u)) & 1u) ? 1 : -1;
            int32_t d1 = ((bits_cur >> ((kw & 15u) * 2u + 1u)) & 1u) ? 1 : -1;
            // Two independent unsigned lanes biased by 0x8000. A packed
            // atomicAdd can carry/borrow across lanes at the endpoints.
            uint32_t* addr = base_ptr + ((blk_off + kw) & w_mask);
            uint32_t old = atomicAdd(addr, 0u);
            for (;;) {
                int lo = (int)(old & 0xffffu) + d0;
                int hi = (int)(old >> 16) + d1;
                uint32_t a = lo < 0 ? 0u : (lo > 65535 ? 65535u : (uint32_t)lo);
                uint32_t b = hi < 0 ? 0u : (hi > 65535 ? 65535u : (uint32_t)hi);
                uint32_t prior = atomicCAS(addr, old, (b << 16) | a);
                if (prior == old) break;
                old = prior;
            }
        }
    }
}

// Kernel 2: Pack 16-bit x2 accumulator slice directly into 1-bit uint32 words
extern "C" __global__ void sdm_pack1bit125(const uint32_t* acc, uint32_t* out1b, uint32_t n_out_words) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_out_words) return;
    const uint32_t* src = acc + (int64_t)idx * 16LL;
    uint32_t packed = 0u;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t v = src[k];
        if ((v & 0xffffu) > 0x8000u) packed |= (1u << (k * 2));
        if ((v >> 16)     > 0x8000u) packed |= (1u << (k * 2 + 1));
    }
    out1b[idx] = packed;
}

// Kernel 3: Count group occupancy across all 4 tiers (used for overlay injection)
extern "C" __global__ void sdm_count125(
    const uint32_t* toks, uint32_t* grp_cnt, uint32_t n_toks, uint32_t g_mask, int n_tiers
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    int64_t tier_stride = (int64_t)g_mask + 1LL;
    for (uint32_t p = 2u + tid; p < n_toks; p += stride) {
        uint32_t hs[4];
        int valid = ctx_hashes_9g125(toks, p, hs);
        int lim = (valid < n_tiers) ? valid : n_tiers;
        for (int ti = 0; ti < lim; ++ti) {
            atomicAdd(grp_cnt + (int64_t)ti * tier_stride + (int64_t)(hs[ti] & g_mask), 1u);
        }
    }
}

// Kernel 4: Lock-free atomicCAS 1-bit SDM hot-injection for Overlay Cartridges (0-BP!)
extern "C" __global__ void sdm_inject1bit125(
    const uint32_t* toks, uint32_t* sdm_1b, uint32_t n_toks, uint32_t g_mask,
    uint32_t words_per_grp, uint32_t k_words, int n_tiers
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t mem_words = words_per_grp >> 4;
    int64_t tier_stride = ((int64_t)g_mask + 1LL) * (int64_t)mem_words;
    uint32_t w_mask = words_per_grp - 1u;
    for (uint32_t p = 2u + tid; p < n_toks; p += stride) {
        uint32_t hs[4];
        int valid = ctx_hashes_9g125(toks, p, hs);
        int lim = (valid < n_tiers) ? valid : n_tiers;
        uint32_t y = toks[p];
        for (int ti = 0; ti < lim; ++ti) {
            uint32_t h = hs[ti];
            uint32_t grp = h & g_mask;
            uint32_t* mem = sdm_1b + (int64_t)ti * tier_stride + (int64_t)grp * (int64_t)mem_words;
            uint32_t seed_y = mix125(h ^ ((y + 1u) * 0x85ebca6bu));
            uint32_t blk_off = (k_words < words_per_grp) ? ((seed_y >> 16) & w_mask) : 0u;
            uint32_t bits_cur = seed_y;
            for (uint32_t kw = 0u; kw < k_words; ++kw) {
                if ((kw & 15u) == 0u && kw > 0u) bits_cur = mix125(seed_y ^ (kw * 0x9e3779b9u));
                uint32_t b0 = (bits_cur >> ((kw & 15u) * 2u)) & 1u;
                uint32_t b1 = (bits_cur >> ((kw & 15u) * 2u + 1u)) & 1u;
                uint32_t wi = (blk_off + kw) & w_mask;
                uint32_t bit_idx = wi * 2u;
                uint32_t w_pos = bit_idx >> 5;
                uint32_t sh = bit_idx & 31u;
                uint32_t clr_mask = ~(3u << sh);
                uint32_t set_mask = ((b1 << 1) | b0) << sh;
                uint32_t old_w = mem[w_pos];
                for (int tries = 0; tries < 32; ++tries) {
                    uint32_t new_w = (old_w & clr_mask) | set_mask;
                    uint32_t prev = atomicCAS(mem + w_pos, old_w, new_w);
                    if (prev == old_w) break;
                    old_w = prev;
                }
            }
        }
    }
}

// Kernel 5: Score candidate tokens against fetched 1-bit SDM rows (works for GPU or SSD-mmap rows!)
extern "C" __global__ void sdm_score_cand125(
    const uint32_t* qhashes, const uint32_t* cands, const uint32_t* qmem, float* out,
    uint32_t nq, uint32_t K, uint32_t words_per_grp, uint32_t k_words
) {
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= nq * K) return;
    uint32_t q = pair / K;
    uint32_t mem_words = words_per_grp >> 4;
    out[pair] = score_1bit_mem125(qhashes[q], cands[pair], qmem + (int64_t)q * (int64_t)mem_words, words_per_grp, k_words);
}

// Kernel 6: 4-Tier 9-Gram Heavy-Hitter sparse index update (uint32 vocab: 24-bit tok | 8-bit count)
extern "C" __global__ void ctx_hh_update125(
    const uint32_t* toks, uint32_t* hh_slots, uint32_t* hh_tags, uint32_t* hh_tot,
    uint32_t n_toks, uint32_t s_mask, uint32_t M_ctx, int n_tiers
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    int64_t tier_slots = (int64_t)s_mask + 1LL;
    for (uint32_t p = 2u + tid; p < n_toks; p += stride) {
        uint32_t hs[4];
        int valid = ctx_hashes_9g125(toks, p, hs);
        int lim = (valid < n_tiers) ? valid : n_tiers;
        uint32_t cur = toks[p] & 0x00ffffffu;
        for (int ti = 0; ti < lim; ++ti) {
            uint32_t h = hs[ti];
            uint32_t tag = (h == 0u) ? 1u : h;
            uint32_t sl0 = h & s_mask;
            uint32_t sl1 = (mix125(h ^ 0x517cc1b7u)) & s_mask;
            if (sl1 == sl0) sl1 = (sl0 + 1u) & s_mask;
            int64_t base_t = (int64_t)ti * tier_slots;
            int64_t chosen = -1LL;
            uint32_t cands_sl[2] = {sl0, sl1};
            for (int w = 0; w < 2; ++w) {
                int64_t g_idx = base_t + (int64_t)cands_sl[w];
                uint32_t ct = hh_tags[g_idx];
                if (ct == tag) { chosen = g_idx; break; }
                if (ct == 0u) {
                    uint32_t old_t = atomicCAS(hh_tags + g_idx, 0u, tag);
                    if (old_t == 0u || old_t == tag) { chosen = g_idx; break; }
                }
            }
            if (chosen < 0LL) continue;
            // Builder only. Reserve the total while updating the entire row.
            // Never persist the sentinel or query a bank under construction.
            uint32_t* total = hh_tot + chosen;
            uint32_t* row = hh_slots + chosen * (int64_t)M_ctx;
            bool pending = true;
            while (pending) {
                uint32_t n = atomicAdd(total, 0u);
                if (n != 0xffffffffu && atomicCAS(total, n, 0xffffffffu) == n) {
                    __threadfence();
                    uint32_t min_cnt = 256u, min_pos = 0u;
                    bool found = false;
                    for (uint32_t k = 0u; k < M_ctx; ++k) {
                        uint32_t val = atomicAdd(row + k, 0u);
                        uint32_t c = val & 0xffu;
                        if (n >= 250u) {
                            c >>= 1;
                            val = c ? ((val & 0xffffff00u) | c) : 0u;
                            atomicExch(row + k, val);
                        }
                        if (c && (val >> 8) == cur) {
                            atomicExch(row + k, val + 1u);
                            found = true;
                        }
                        if (c < min_cnt) { min_cnt = c; min_pos = k; }
                    }
                    if (!found && min_cnt <= 1u)
                        atomicExch(row + min_pos, (cur << 8) | 1u);
                    __threadfence();
                    atomicExch(total, (n >= 250u ? n >> 1 : n) + 1u);
                    pending = false;
                }
            }
        }
    }
}

// Kernel 7: 9-Gram Strict Hierarchical Early-Exit Backoff Batch Prior + 1-Bit SDM Scoring
extern "C" __global__ void uhd_batch_prior_sdm125(
    const uint32_t* inp, const uint32_t* y_next,
    const uint32_t* hh_slots, const uint32_t* hh_tags, const uint32_t* hh_tot,
    const uint32_t* sdm_1b, const uint32_t* grp_cnt,
    int32_t* out_ids, float* out_boost, float* out_exact, float* out_meta,
    uint32_t B, uint32_t T, uint32_t s_mask, uint32_t M_ctx,
    uint32_t g_mask, uint32_t words_per_grp, uint32_t k_words, int use_loo, int strict_backoff
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = B * T;
    if (idx >= total) return;
    uint32_t b = idx / T;
    uint32_t t = idx - b * T;

    const int K_OUT = 12;
    int32_t* ids_p = out_ids + (int64_t)idx * K_OUT;
    float* bst_p   = out_boost + (int64_t)idx * K_OUT;
    float* ext_p   = out_exact + (int64_t)idx * K_OUT;
    float* met_p   = out_meta + (int64_t)idx * 8;

    for (int k = 0; k < K_OUT; ++k) { ids_p[k] = 0; bst_p[k] = 0.0f; ext_p[k] = 0.0f; }
    for (int m = 0; m < 8; ++m) met_p[m] = 0.0f;

    const uint32_t* row_in = inp + (int64_t)b * (int64_t)T;
    uint32_t hs[4];
    int valid_tiers = ctx_hashes_9g125(row_in, t + 1u, hs);
    if (valid_tiers <= 0) return;

    uint32_t yt = (use_loo != 0) ? y_next[idx] : 0xffffffffu;
    int64_t tier_slots = (int64_t)s_mask + 1LL;

    int32_t loc_ids[12];
    float loc_bst[12];
    float loc_hi[12];
    int n_found = 0;
    float max_p = 0.0f;
    float hi_hit = 0.0f;
    int used_tier_mask = 0;

    const float tw[4] = {0.50f, 0.95f, 1.35f, 1.80f};
    const float hw_arr[4] = {0.65f, 1.25f, 1.70f, 2.20f};
    const int order[4] = {3, 2, 1, 0};

    for (int oi = 0; oi < 4; ++oi) {
        int ti = order[oi];
        if (ti >= valid_tiers) continue;

        uint32_t h = hs[ti];
        uint32_t tag = (h == 0u) ? 1u : h;
        uint32_t sl0 = h & s_mask;
        uint32_t sl1 = (mix125(h ^ 0x517cc1b7u)) & s_mask;
        if (sl1 == sl0) sl1 = (sl0 + 1u) & s_mask;
        int64_t base_t = (int64_t)ti * tier_slots;

        int64_t g_idx = -1LL;
        if (hh_tags[base_t + (int64_t)sl0] == tag) g_idx = base_t + (int64_t)sl0;
        else if (hh_tags[base_t + (int64_t)sl1] == tag) g_idx = base_t + (int64_t)sl1;
        if (g_idx < 0LL) continue;

        int tot_c = (int)hh_tot[g_idx];
        if (use_loo != 0 && tot_c > 0) tot_c -= 1;
        if (tot_c <= 0) continue;

        used_tier_mask |= (1 << ti);
        met_p[ti] = logf(1.0f + (float)tot_c) * 0.1f;
        const uint32_t* srow = hh_slots + g_idx * (int64_t)M_ctx;
        float denom = (float)tot_c + 1.2f;
        float tier_max_p = 0.0f;

        for (uint32_t k = 0u; k < M_ctx; ++k) {
            uint32_t val = srow[k];
            if (val == 0u) continue;
            uint32_t tk = val >> 8;
            int cn = (int)(val & 0xffu);
            if (use_loo != 0 && tk == yt && cn > 0) cn -= 1;
            if (cn <= 0) continue;

            float prob = (float)cn / denom;
            if (prob > max_p) max_p = prob;
            if (prob > tier_max_p) tier_max_p = prob;
            float ev = tw[ti] * logf(1.0f + (float)cn) * sqrtf(prob);
            float hi_ev = 0.0f;
            if (prob >= 0.45f) {
                hi_ev = hw_arr[ti] * prob * logf(1.0f + (float)cn);
                if (hi_ev > hi_hit) hi_hit = hi_ev;
            }

            int pos = -1;
            for (int j = 0; j < n_found; ++j) {
                if ((uint32_t)loc_ids[j] == tk) { pos = j; break; }
            }
            if (pos >= 0) {
                loc_bst[pos] += ev;
                loc_hi[pos]  += hi_ev;
            } else if (n_found < K_OUT) {
                loc_ids[n_found] = (int32_t)tk;
                loc_bst[n_found] = ev;
                loc_hi[n_found]  = hi_ev;
                n_found++;
            } else {
                int w_idx = 0; float w_val = loc_bst[0];
                for (int j = 1; j < K_OUT; ++j) {
                    if (loc_bst[j] < w_val) { w_val = loc_bst[j]; w_idx = j; }
                }
                if (ev > w_val) {
                    loc_ids[w_idx] = (int32_t)tk;
                    loc_bst[w_idx] = ev;
                    loc_hi[w_idx]  = hi_ev;
                }
            }
        }
        if (strict_backoff != 0 && ti >= 1 && tier_max_p >= 0.45f) {
            break;
        }
    }

    uint32_t mem_words = words_per_grp >> 4;
    int64_t g_tier_stride = (int64_t)g_mask + 1LL;
    int64_t sdm_tier_stride = g_tier_stride * (int64_t)mem_words;
    const float sw[4] = {0.35f, 0.80f, 1.25f, 1.70f};
    float max_sdm = 0.0f;

    for (int j = 0; j < n_found; ++j) {
        uint32_t cand = (uint32_t)loc_ids[j];
        float sdm_sum = 0.0f;
        float sdm_hi  = 0.0f;
        for (int ti = 0; ti < valid_tiers; ++ti) {
            if (strict_backoff != 0 && (used_tier_mask & (1 << ti)) == 0) continue;
            uint32_t h = hs[ti];
            uint32_t grp = h & g_mask;
            if (grp_cnt[(int64_t)ti * g_tier_stride + (int64_t)grp] == 0u) continue;
            const uint32_t* mem = sdm_1b + (int64_t)ti * sdm_tier_stride + (int64_t)grp * (int64_t)mem_words;
            float sim = score_1bit_mem125(h, cand, mem, words_per_grp, k_words);
            if (sim > 0.12f) {
                float clean = sim - 0.12f;
                sdm_sum += sw[ti] * clean * 2.5f;
                sdm_hi  += sw[ti] * clean * 2.2f;
            }
        }
        if (sdm_sum > max_sdm) max_sdm = sdm_sum;
        float tot_b = loc_bst[j] + sdm_sum;
        float ex_b = (loc_hi[j] > 0.0f && sdm_hi > 0.15f) ? (loc_hi[j] * (0.65f + sdm_hi)) : 0.0f;
        ids_p[j] = loc_ids[j];
        bst_p[j] = (tot_b > 16.0f) ? 16.0f : tot_b;
        ext_p[j] = (ex_b  > 18.0f) ? 18.0f : ex_b;
    }

    met_p[4] = max_p;
    met_p[5] = (max_sdm > 4.0f) ? 4.0f : max_sdm;
    met_p[6] = (hi_hit  > 4.0f) ? 4.0f : hi_hit;
    met_p[7] = (n_found > 0) ? 1.0f : 0.0f;
}

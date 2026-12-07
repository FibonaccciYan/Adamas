/*
 * Custom AscendC (dav-2201 / Ascend 910B2) 2-bit Manhattan Sparse Attention Kernels for Adamas.
 *
 * Supports:
 *   - All budgets 2 <= budget <= 4096 (cand_stride = 64..4096, zero fallback!)
 *   - Both FP16 (half) and BF16 (bfloat16_t) execution
 *   - Both contiguous single-stream KV layout (tail_base_tile == 0) and
 *     shared-prefill virtual-tail multi-budget layout (tail_base_tile > 0)
 *   - Both Adamas.py (include_cur == 0: Top-(K-1) on <pos + force current token) and
 *     HF evaluation/LongBench (include_cur == 1: Top-K on <=pos inclusive)
 */

#include "kernel_operator.h"

using namespace AscendC;

static constexpr uint32_t TILE_N = 256;
static constexpr uint32_t NUM_PLANES = 32;
static constexpr uint32_t MAX_BUDGET = 4096;

template <typename T>
struct AdamasDtypeTraits;

template <>
struct AdamasDtypeTraits<half> {
    static constexpr float TH_Q0 = -1.349609375f; // exact half(-1.35f) = -691/512
    static constexpr float TH_Q2 =  1.349609375f; // exact half( 1.35f) =  691/512
    static constexpr float TH_K0 = -2.259765625f; // exact half(-2.26f) = -1157/512
    static constexpr float TH_K2 =  2.259765625f; // exact half( 2.26f) =  1157/512
};

template <>
struct AdamasDtypeTraits<bfloat16_t> {
    static constexpr float TH_Q0 = -1.3515625f; // exact bfloat16(-1.35f) = -173/128
    static constexpr float TH_Q2 =  1.3515625f; // exact bfloat16( 1.35f) =  173/128
    static constexpr float TH_K0 = -2.265625f;  // exact bfloat16(-2.26f) = -145/64
    static constexpr float TH_K2 =  2.265625f;  // exact bfloat16( 2.26f) =  145/64
};

template <typename T>
__aicore__ inline void adamas_2bit_stage1_impl(
    GM_ADDR qkv_gm,           // [48, 128] T: [q(32,128); k(8,128); v(8,128)]
    GM_ADDR cos_gm,           // [128] T
    GM_ADDR sin_gm,           // [128] T
    GM_ADDR q_rot_out_gm,     // [32, 128] T (written by sub==4)
    GM_ADDR kv_layer_gm,      // [16, alloc_seq_len, 128] T (written by writer_sub)
    GM_ADDR kcode_gm,         // [8, max_tiles, 32, 256] uint8_t (written by writer_sub)
    GM_ADDR static_tables_gm, // [13440] int32_t
    GM_ADDR state_gm,         // [4] int64_t: [cur_pos] or [prefill_len, cur_step, ...]
    GM_ADDR cand_d_gm,        // [48, cand_stride] half
    GM_ADDR cand_i_gm,        // [48, cand_stride] int32_t
    GM_ADDR qk_norm_gm,       // nullptr (Llama) or [256] T = [q_norm(128), k_norm(128)] (Qwen3)
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t cand_stride,     // multiple of 64 in [64 .. 4096]
    uint32_t target_k,        // budget - 1 (include_cur==0) or budget (include_cur==1)
    uint32_t tail_base_tile,  // 0 for contiguous mode, >0 for virtual-tail mode
    uint32_t include_cur,     // 0 or 1
    float qk_norm_eps         // RMSNorm epsilon (e.g. 1e-6f for Qwen3)
) {
    uint32_t bid = GetBlockIdx();
    if (bid >= 48) return;
    uint32_t h = bid / 6;
    uint32_t sub = bid % 6;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(inQ, 2, NUM_PLANES * TILE_N);
    pipe.InitBuffer(ub, 175 * 1024);

    // Phase A: Fused RoPE + KV Cache Update + FWHT + 2-bit Quantization + Horner SWAR-LUT
    LocalTensor<int32_t>  swar_lut  = ub.Get<int32_t>();
    LocalTensor<int32_t>  base_lut0 = swar_lut[8192];
    LocalTensor<uint32_t> fwht_perm = base_lut0[4096].ReinterpretCast<uint32_t>();
    LocalTensor<float>    fwht_sign = base_lut0[8576].ReinterpretCast<float>();

    LocalTensor<T>       qkv_t    = swar_lut[21248].ReinterpretCast<T>();      // 1024 T (rot Q/K/V, never overwritten!)
    LocalTensor<T>       hqk_t    = qkv_t[1024];                               // 1024 T (disjoint FWHT output!)
    LocalTensor<float>   x_f32    = hqk_t[1024].template ReinterpretCast<float>(); // 640 float
    LocalTensor<float>   cs_f32   = x_f32[640];                                // 256 float
    LocalTensor<float>   t0_f32   = cs_f32[256];                               // 640 float
    LocalTensor<float>   t1_f32   = t0_f32[640];                               // 640 float
    LocalTensor<uint8_t> m_gt0    = t1_f32[640].ReinterpretCast<uint8_t>();    // 1024 uint8
    LocalTensor<uint8_t> kt_full  = m_gt0[1024];                               // 8192 uint8
    LocalTensor<int64_t> pos_ub   = kt_full[8192].ReinterpretCast<int64_t>();  // 4 int64 (32 B)

    GlobalTensor<int32_t> st_gm;
    st_gm.SetGlobalBuffer((__gm__ int32_t*)static_tables_gm, 13440);
    DataCopy(base_lut0, st_gm, 13056);

    GlobalTensor<T>       qkv_g;
    GlobalTensor<T>       cos_g;
    GlobalTensor<T>       sin_g;
    GlobalTensor<int64_t> pos_g;
    qkv_g.SetGlobalBuffer((__gm__ T*)qkv_gm, 48 * 128);
    cos_g.SetGlobalBuffer((__gm__ T*)cos_gm, 128);
    sin_g.SetGlobalBuffer((__gm__ T*)sin_gm, 128);
    pos_g.SetGlobalBuffer((__gm__ int64_t*)state_gm, 4);

    DataCopy(qkv_t[0],   qkv_g[(h * 4) * 128], 512);
    DataCopy(qkv_t[768], cos_g, 128);
    DataCopy(qkv_t[896], sin_g, 128);
    DataCopy(pos_ub,     pos_g, 4);
    DataCopy(qkv_t[512], qkv_g[(32 + h) * 128], 128);
    DataCopy(qkv_t[640], qkv_g[(40 + h) * 128], 128);
    if (qk_norm_gm != nullptr) {
        GlobalTensor<T> qkn_g;
        qkn_g.SetGlobalBuffer((__gm__ T*)qk_norm_gm, 256);
        DataCopy(hqk_t[0], qkn_g, 256);
    }
    PipeBarrier<PIPE_ALL>();

    __ubuf__ int64_t* state_ptr = (__ubuf__ int64_t*)pos_ub.GetPhyAddr();
    uint32_t write_pos = 0;
    uint32_t k_tile_idx = 0;
    uint32_t writer_sub = 5;
    uint32_t t_start = 0;
    uint32_t t_end = 0;
    uint32_t global_start = 0;
    uint32_t part_valid_end = 0;

    if (tail_base_tile == 0) {
        uint32_t cur_pos = (uint32_t)state_ptr[0];
        write_pos = cur_pos;
        uint32_t scan_len = cur_pos + include_cur;
        uint32_t total_tiles = (scan_len + TILE_N - 1) >> 8;
        uint32_t tiles_per_sub = (total_tiles + 5) / 6;
        k_tile_idx = write_pos >> 8;
        writer_sub = (k_tile_idx < total_tiles && tiles_per_sub > 0) ? (k_tile_idx / tiles_per_sub) : 5;
        t_start = sub * tiles_per_sub;
        t_end = t_start + tiles_per_sub;
        if (t_end > total_tiles) t_end = total_tiles;
        global_start = t_start << 8;
        part_valid_end = scan_len;
    } else {
        uint32_t prefill_len = (uint32_t)state_ptr[0];
        uint32_t cur_step    = (uint32_t)state_ptr[1];
        write_pos = (tail_base_tile << 8) + cur_step;
        k_tile_idx = write_pos >> 8;
        writer_sub = 5;
        if (sub < 5) {
            uint32_t prefill_tiles = (prefill_len + TILE_N - 1) >> 8;
            uint32_t tiles_per_sub5 = (prefill_tiles + 4) / 5;
            t_start = sub * tiles_per_sub5;
            t_end = t_start + tiles_per_sub5;
            if (t_end > prefill_tiles) t_end = prefill_tiles;
            global_start = t_start << 8;
            part_valid_end = prefill_len;
        } else {
            uint32_t tail_scan_len = cur_step + include_cur;
            uint32_t tail_tiles = (tail_scan_len + TILE_N - 1) >> 8;
            t_start = tail_base_tile;
            t_end = tail_base_tile + tail_tiles;
            global_start = tail_base_tile << 8;
            part_valid_end = global_start + tail_scan_len;
        }
    }

    uint32_t n_qk = (sub == writer_sub) ? 5 : 4;
    uint32_t n_elems = n_qk * 128;
    Cast(x_f32, qkv_t[0], RoundMode::CAST_NONE, n_elems);
    Cast(cs_f32, qkv_t[768], RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();

    if (qk_norm_gm != nullptr) {
        Cast(t1_f32, hqk_t[0], RoundMode::CAST_NONE, 256);
        Mul(t0_f32, x_f32, x_f32, n_elems);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams redP = {1, 1, 1, 16, 16, 16};
        Add(t0_f32[0], t0_f32[0], t0_f32[64], 64, n_qk, redP);
        PipeBarrier<PIPE_V>();
        Add(t0_f32[0], t0_f32[0], t0_f32[32], 32, n_qk, redP);
        PipeBarrier<PIPE_V>();
        Add(t0_f32[0], t0_f32[0], t0_f32[16], 16, n_qk, redP);
        PipeBarrier<PIPE_V>();
        Add(t0_f32[0], t0_f32[0], t0_f32[8],  8,  n_qk, redP);
        PipeBarrier<PIPE_ALL>();

        __ubuf__ float* p_red = (__ubuf__ float*)t0_f32.GetPhyAddr();
        for (uint32_t j = 0; j < n_qk; ++j) {
            __ubuf__ float* pj = p_red + j * 128;
            float s = ((pj[0] + pj[4]) + (pj[1] + pj[5])) + ((pj[2] + pj[6]) + (pj[3] + pj[7]));
            p_red[j] = s * (1.0f / 128.0f) + qk_norm_eps;
        }
        for (uint32_t j = n_qk; j < 8; ++j) {
            p_red[j] = 1.0f;
        }
        PipeBarrier<PIPE_ALL>();
        Sqrt(t0_f32[0], t0_f32[0], 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < n_qk; ++j) {
            float rstd = 1.0f / p_red[j];
            Muls(x_f32[j * 128], x_f32[j * 128], rstd, 128);
        }
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams qnMulP = {1, 1, 1, 16, 16, 0};
        Mul(x_f32[0],  x_f32[0],  t1_f32[0],  64, 4, qnMulP);
        Mul(x_f32[64], x_f32[64], t1_f32[64], 64, 4, qnMulP);
        if (n_qk == 5) {
            Mul(x_f32[512], x_f32[512], t1_f32[128], 128);
        }
        PipeBarrier<PIPE_V>();
        Cast(qkv_t[0], x_f32, RoundMode::CAST_RINT, n_elems);
        PipeBarrier<PIPE_V>();
        Cast(x_f32, qkv_t[0], RoundMode::CAST_NONE, n_elems);
        PipeBarrier<PIPE_V>();
    }

    BinaryRepeatParams ropeMulP = {1, 1, 1, 16, 16, 0};
    BinaryRepeatParams ropeAddP = {1, 1, 1, 16, 16, 16};
    Mul(t0_f32[0],  x_f32[0],  cs_f32[0],   64, n_qk, ropeMulP);
    Mul(t1_f32[0],  x_f32[64], cs_f32[128], 64, n_qk, ropeMulP);
    Mul(t0_f32[64], x_f32[64], cs_f32[64],  64, n_qk, ropeMulP);
    Mul(t1_f32[64], x_f32[0],  cs_f32[192], 64, n_qk, ropeMulP);
    PipeBarrier<PIPE_V>();
    Sub(x_f32[0],  t0_f32[0],  t1_f32[0],  64, n_qk, ropeAddP);
    Add(x_f32[64], t0_f32[64], t1_f32[64], 64, n_qk, ropeAddP);
    PipeBarrier<PIPE_V>();

    Cast(qkv_t[0], x_f32, RoundMode::CAST_RINT, n_elems);
    PipeBarrier<PIPE_ALL>();

    if (sub == 4) {
        GlobalTensor<T> qr_dst;
        qr_dst.SetGlobalBuffer((__gm__ T*)q_rot_out_gm + (uint64_t)(h * 4) * 128, 512);
        DataCopy(qr_dst, qkv_t[0], 512);
    }
    if (sub == writer_sub) {
        GlobalTensor<T> k_dst;
        GlobalTensor<T> v_dst;
        k_dst.SetGlobalBuffer((__gm__ T*)kv_layer_gm + ((uint64_t)h * alloc_seq_len + write_pos) * 128, 128);
        v_dst.SetGlobalBuffer((__gm__ T*)kv_layer_gm + ((uint64_t)(8 + h) * alloc_seq_len + write_pos) * 128, 128);
        DataCopy(k_dst, qkv_t[512], 128);
        DataCopy(v_dst, qkv_t[640], 128);
    }

    Cast(x_f32, qkv_t[0], RoundMode::CAST_NONE, n_elems);
    PipeBarrier<PIPE_V>();
    for (uint32_t st = 0; st < 7; ++st) {
        Gather(t0_f32, x_f32, fwht_perm[st * 640], (uint32_t)0, n_elems);
        Mul(t1_f32, x_f32, fwht_sign[st * 640], n_elems);
        PipeBarrier<PIPE_V>();
        Add(x_f32, t0_f32, t1_f32, n_elems);
        PipeBarrier<PIPE_V>();
    }
    Muls(x_f32, x_f32, 0.08837890625f, n_elems); // exact fp16/bf16(1/sqrt(128)) = 181/2048
    PipeBarrier<PIPE_V>();
    Cast(hqk_t[0], x_f32, RoundMode::CAST_RINT, n_elems);
    PipeBarrier<PIPE_V>();
    Cast(x_f32, hqk_t[0], RoundMode::CAST_NONE, n_elems);
    PipeBarrier<PIPE_V>();

    LocalTensor<uint8_t> m_gt1 = m_gt0[256];
    LocalTensor<uint8_t> m_gt2 = m_gt0[512];
    Compares(m_gt0, x_f32[0], AdamasDtypeTraits<T>::TH_Q0, CMPMODE::GT, 512);
    Compares(m_gt1, x_f32[0], 0.0f,                        CMPMODE::GT, 512);
    Compares(m_gt2, x_f32[0], AdamasDtypeTraits<T>::TH_Q2, CMPMODE::GT, 512);
    if (sub == writer_sub) {
        Compares(m_gt0[128], x_f32[512], AdamasDtypeTraits<T>::TH_K0, CMPMODE::GT, 128);
        Compares(m_gt1[128], x_f32[512], 0.0f,                        CMPMODE::GT, 128);
        Compares(m_gt2[128], x_f32[512], AdamasDtypeTraits<T>::TH_K2, CMPMODE::GT, 128);
    }
    PipeBarrier<PIPE_ALL>();

    __ubuf__ uint32_t* b0_u32 = (__ubuf__ uint32_t*)m_gt0.GetPhyAddr();
    __ubuf__ uint32_t* b1_u32 = (__ubuf__ uint32_t*)m_gt1.GetPhyAddr();
    __ubuf__ uint32_t* b2_u32 = (__ubuf__ uint32_t*)m_gt2.GetPhyAddr();
    uint32_t q_bits0[16], q_bits1[16], q_bits2[16];
    for (int w = 0; w < 16; ++w) {
        q_bits0[w] = b0_u32[w];
        q_bits1[w] = b1_u32[w];
        q_bits2[w] = b2_u32[w];
    }

    if (sub == writer_sub) {
        uint32_t k_b0[4], k_b1[4], k_b2[4];
        __ubuf__ uint32_t* kb0 = (__ubuf__ uint32_t*)(m_gt0.GetPhyAddr()) + 32;
        __ubuf__ uint32_t* kb1 = (__ubuf__ uint32_t*)(m_gt1.GetPhyAddr()) + 32;
        __ubuf__ uint32_t* kb2 = (__ubuf__ uint32_t*)(m_gt2.GetPhyAddr()) + 32;
        for (int w = 0; w < 4; ++w) {
            k_b0[w] = kb0[w]; k_b1[w] = kb1[w]; k_b2[w] = kb2[w];
        }
        uint32_t k_lane = write_pos & 255;
        GlobalTensor<uint8_t> kc_gm;
        kc_gm.SetGlobalBuffer((__gm__ uint8_t*)kcode_gm + ((uint64_t)h * max_tiles + k_tile_idx) * 8192, 8192);
        DataCopy(kt_full, kc_gm, 8192);
        PipeBarrier<PIPE_ALL>();
        __ubuf__ uint8_t* ktp = (__ubuf__ uint8_t*)kt_full.GetPhyAddr();
        for (uint32_t m = 0; m < 32; ++m) {
            uint32_t bit_base = m * 4;
            uint32_t w = bit_base >> 5;
            uint32_t sh = bit_base & 31;
            uint8_t packed = 0;
            for (uint32_t s = 0; s < 4; ++s) {
                uint32_t bit = sh + s;
                uint8_t c = ((k_b0[w] >> bit) & 1u) + ((k_b1[w] >> bit) & 1u) + ((k_b2[w] >> bit) & 1u);
                packed |= (uint8_t)(c << (2 * s));
            }
            ktp[m * 256 + k_lane] = packed;
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(kc_gm, kt_full, 8192);
    }

    Duplicate(swar_lut, (int32_t)0, 8192);
    PipeBarrier<PIPE_V>();
    for (int g = 3; g >= 0; --g) {
        if (g < 3) {
            Muls(swar_lut, swar_lut, (int32_t)256, 8192);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t s = 0; s < 4; ++s) {
            for (uint32_t m = 0; m < 32; ++m) {
                uint32_t d_idx = (uint32_t)g * 128 + m * 4 + s;
                uint32_t w = d_idx >> 5;
                uint32_t bit = d_idx & 31;
                uint32_t qc = ((q_bits0[w] >> bit) & 1u) + ((q_bits1[w] >> bit) & 1u) + ((q_bits2[w] >> bit) & 1u);
                Add(swar_lut[m * 256], swar_lut[m * 256], base_lut0[(s * 4 + qc) * 256], 256);
            }
            PipeBarrier<PIPE_V>();
        }
    }
    PipeBarrier<PIPE_ALL>();

    // Phase B: Single-pass 8192-wide Gather + GatherMask 8-cycle deinterleave
    LocalTensor<int32_t>  pbase_8k = swar_lut[8192];                            // 8192 int32 (32 KB)
    LocalTensor<int32_t>  iota_256 = pbase_8k[8192];                            // 256 int32 (1 KB)
    LocalTensor<uint16_t> gmpat    = iota_256[256].ReinterpretCast<uint16_t>(); // 256 uint16 (512 B)
    LocalTensor<int32_t>  idx_8k   = iota_256[384];                             // 8192 int32 (32 KB)
    LocalTensor<int32_t>  val_8k   = idx_8k[8192];                              // 8192 int32 (32 KB)
    LocalTensor<half>     all_dmin = val_8k[8192].ReinterpretCast<half>();      // up to 23296 half (45.5 KB)

    LocalTensor<half> tmp_h8k = val_8k.ReinterpretCast<half>();
    LocalTensor<half> f0      = idx_8k.ReinterpretCast<half>();
    LocalTensor<half> f1      = f0[1024];
    LocalTensor<half> g0_h    = f1[1024];
    LocalTensor<half> g1_h    = g0_h[256];
    LocalTensor<half> g2_h    = g1_h[256];

    for (uint32_t m = 0; m < 32; ++m) {
        Duplicate(pbase_8k[m * 256], (int32_t)(m * 1024), 256);
    }
    DataCopy(iota_256, st_gm[13056], 384);

    uint32_t my_tiles = (t_end > t_start) ? (t_end - t_start) : 0;

    GlobalTensor<uint8_t> khead_gm;
    khead_gm.SetGlobalBuffer((__gm__ uint8_t*)kcode_gm + (uint64_t)h * max_tiles * 8192, (uint64_t)max_tiles * 8192);
    LocalTensor<uint32_t> idx_u32_8k = idx_8k.ReinterpretCast<uint32_t>();

    if (my_tiles > 0) {
        LocalTensor<uint8_t> kt0 = inQ.AllocTensor<uint8_t>();
        DataCopy(kt0, khead_gm[(uint64_t)t_start * 8192], 8192);
        inQ.EnQue(kt0);
    }
    PipeBarrier<PIPE_ALL>();

    GatherMaskParams deintParams = {1, 1, 8, 8};
    uint64_t dummyCnt = 0;

    for (uint32_t local_t = 0; local_t < my_tiles; ++local_t) {
        if (local_t + 1 < my_tiles) {
            LocalTensor<uint8_t> kt_next = inQ.AllocTensor<uint8_t>();
            DataCopy(kt_next, khead_gm[(uint64_t)(t_start + local_t + 1) * 8192], 8192);
            inQ.EnQue(kt_next);
        }

        LocalTensor<uint8_t> kt = inQ.DeQue<uint8_t>();

        Cast(tmp_h8k, kt, RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_V>();
        inQ.FreeTensor(kt);

        Cast(idx_8k, tmp_h8k, RoundMode::CAST_RINT, 8192);
        PipeBarrier<PIPE_V>();
        Muls(idx_8k, idx_8k, (int32_t)4, 8192);
        PipeBarrier<PIPE_V>();
        Add(idx_8k, idx_8k, pbase_8k, 8192);
        PipeBarrier<PIPE_V>();
        Gather(val_8k, swar_lut, idx_u32_8k, (uint32_t)0, 8192);
        PipeBarrier<PIPE_V>();

        for (uint32_t q = 0; q < 4; ++q) {
            Add(val_8k[q * 2048], val_8k[q * 2048], val_8k[q * 2048 + 1024], 1024);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0; q < 4; ++q) {
            Add(val_8k[q * 2048], val_8k[q * 2048], val_8k[q * 2048 + 512], 512);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 0; q < 4; ++q) {
            Add(val_8k[q * 2048], val_8k[q * 2048], val_8k[q * 2048 + 256], 256);
        }
        PipeBarrier<PIPE_V>();

        Cast(f0, val_8k[0].ReinterpretCast<uint8_t>(),    RoundMode::CAST_NONE, 1024);
        Cast(f1, val_8k[2048].ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, 1024);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, 1024);
        Cast(f1, val_8k[4096].ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, 1024);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, 1024);
        Cast(f1, val_8k[6144].ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, 1024);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, 1024);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> d_out = all_dmin[local_t * 256];
        GatherMask(g0_h,  f0, gmpat[0],   true, 1024, deintParams, dummyCnt);
        GatherMask(g1_h,  f0, gmpat[64],  true, 1024, deintParams, dummyCnt);
        GatherMask(g2_h,  f0, gmpat[128], true, 1024, deintParams, dummyCnt);
        GatherMask(d_out, f0, gmpat[192], true, 1024, deintParams, dummyCnt);
        ResetMask();
        PipeBarrier<PIPE_V>();
        Min(g0_h, g0_h, g1_h, 256);
        Min(g2_h, g2_h, d_out, 256);
        PipeBarrier<PIPE_V>();
        Min(d_out, g0_h, g2_h, 256);
        PipeBarrier<PIPE_V>();
    }

    // Phase C: Pure Hardware Vector Compares + 4096-chunked GatherMask Top-K (up to cand_stride <= 4096)
    LocalTensor<half>    compact_d   = swar_lut.ReinterpretCast<half>();          // 32768 half (64 KB) during bsearch
    LocalTensor<int32_t> iota_4k     = idx_8k;                                    // 4096 int32
    LocalTensor<int32_t> cur_iota_4k = idx_8k[4096];                              // 4096 int32
    LocalTensor<int32_t> chunk_c_i   = val_8k;                                    // 4096 int32
    LocalTensor<uint8_t> cmp_mask    = val_8k[6144].ReinterpretCast<uint8_t>();   // 4096 uint8

    uint32_t n_aligned = my_tiles << 8;
    uint32_t valid_total = 0;
    if (part_valid_end > global_start) {
        valid_total = part_valid_end - global_start;
        if (valid_total > n_aligned) valid_total = n_aligned;
    }

    if (valid_total < n_aligned) {
        PipeBarrier<PIPE_ALL>();
        __ubuf__ half* dm_tail = (__ubuf__ half*)all_dmin.GetPhyAddr();
        for (uint32_t p = valid_total; p < n_aligned; ++p) {
            dm_tail[p] = (half)10000.0f;
        }
        PipeBarrier<PIPE_ALL>();
    }

    GatherMaskParams compactParams = {1, 1, 8, 8};

    int32_t thresh = 384;
    if (valid_total > target_k && n_aligned > 0) {
        int32_t lo = 0, hi = 384;
        Compares(cmp_mask, all_dmin, (half)128.0f, CMPMODE::LE, n_aligned);
        PipeBarrier<PIPE_V>();
        GatherMask(compact_d, all_dmin, cmp_mask.ReinterpretCast<uint16_t>(), true, n_aligned, compactParams, dummyCnt);
        ResetMask();
        PipeBarrier<PIPE_ALL>();
        if ((uint64_t)GetGatherMaskRemainCount() >= target_k) {
            hi = 128;
        } else {
            lo = 129;
        }
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            Compares(cmp_mask, all_dmin, (half)(float)mid, CMPMODE::LE, n_aligned);
            PipeBarrier<PIPE_V>();
            GatherMask(compact_d, all_dmin, cmp_mask.ReinterpretCast<uint16_t>(), true, n_aligned, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            uint64_t cnt = (uint64_t)GetGatherMaskRemainCount();
            if (cnt >= target_k) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        thresh = lo;
    }

    // After bsearch, swar_lut [0..16384) is free: place 4096-cap out_i_ub & out_d_ub in [8192..14336)!
    LocalTensor<float>   dmin_f32_4k = swar_lut.ReinterpretCast<float>();         // [0..4096) float (16 KB)
    LocalTensor<float>   chunk_c_df  = swar_lut[4096].ReinterpretCast<float>();   // [4096..8192) float (16 KB)
    LocalTensor<int32_t> out_i_ub    = swar_lut[8192];                            // [8192..12288) int32 (16 KB, up to 4096)
    LocalTensor<half>    out_d_ub    = swar_lut[12288].ReinterpretCast<half>();   // [12288..14336) half (8 KB, up to 4096)

    Duplicate(out_d_ub, (half)10000.0f, cand_stride);
    Duplicate(out_i_ub, (int32_t)0, cand_stride);
    if (n_aligned > 0) {
        uint32_t iota_tiles = (my_tiles < 16) ? my_tiles : 16;
        for (uint32_t t = 0; t < iota_tiles; ++t) {
            Adds(iota_4k[t * 256], iota_256, (int32_t)(t << 8), 256);
        }
    }
    PipeBarrier<PIPE_ALL>();

    __ubuf__ half*    od_ptr  = (__ubuf__ half*)out_d_ub.GetPhyAddr();
    __ubuf__ int32_t* oi_ptr  = (__ubuf__ int32_t*)out_i_ub.GetPhyAddr();
    __ubuf__ float*   cdf_ptr = (__ubuf__ float*)chunk_c_df.GetPhyAddr();
    __ubuf__ int32_t* ci_ptr  = (__ubuf__ int32_t*)chunk_c_i.GetPhyAddr();

    uint32_t fw = 0;
    if (thresh > 0 && n_aligned > 0) {
        float lt_val_f = (float)(thresh - 1);
        for (uint32_t cs = 0; cs < n_aligned && fw < target_k; cs += 4096) {
            uint32_t clen = n_aligned - cs;
            if (clen > 4096) clen = 4096;
            Cast(dmin_f32_4k, all_dmin[cs], RoundMode::CAST_NONE, clen);
            Adds(cur_iota_4k, iota_4k, (int32_t)(global_start + cs), clen);
            PipeBarrier<PIPE_V>();
            Compares(cmp_mask, dmin_f32_4k, lt_val_f, CMPMODE::LE, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(chunk_c_df, dmin_f32_4k, cmp_mask.ReinterpretCast<uint32_t>(), true, clen, compactParams, dummyCnt);
            GatherMask(chunk_c_i, cur_iota_4k, cmp_mask.ReinterpretCast<uint32_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            uint64_t cnt_i = (uint64_t)GetGatherMaskRemainCount();
            if (cnt_i > 0) {
                uint32_t take = (uint32_t)cnt_i;
                if (fw + take > target_k) take = target_k - fw;
                for (uint32_t k = 0; k < take; ++k) {
                    od_ptr[fw] = (half)cdf_ptr[k];
                    oi_ptr[fw] = ci_ptr[k];
                    fw++;
                }
            }
        }
    }

    if (fw < target_k && n_aligned > 0) {
        half eq_val = (half)(float)thresh;
        float eq_val_f = (float)thresh;
        for (uint32_t cs = 0; cs < n_aligned && fw < target_k; cs += 4096) {
            uint32_t clen = n_aligned - cs;
            if (clen > 4096) clen = 4096;
            Cast(dmin_f32_4k, all_dmin[cs], RoundMode::CAST_NONE, clen);
            Adds(cur_iota_4k, iota_4k, (int32_t)(global_start + cs), clen);
            PipeBarrier<PIPE_V>();
            Compares(cmp_mask, dmin_f32_4k, eq_val_f, CMPMODE::EQ, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(chunk_c_i, cur_iota_4k, cmp_mask.ReinterpretCast<uint32_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            uint64_t cnt_i = (uint64_t)GetGatherMaskRemainCount();
            if (cnt_i > 0) {
                uint32_t take = (uint32_t)cnt_i;
                if (fw + take > target_k) take = target_k - fw;
                for (uint32_t k = 0; k < take; ++k) {
                    od_ptr[fw] = eq_val;
                    oi_ptr[fw] = ci_ptr[k];
                    fw++;
                }
            }
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<half>    cd_g;
    GlobalTensor<int32_t> ci_g;
    cd_g.SetGlobalBuffer((__gm__ half*)cand_d_gm + (uint64_t)bid * cand_stride, cand_stride);
    ci_g.SetGlobalBuffer((__gm__ int32_t*)cand_i_gm + (uint64_t)bid * cand_stride, cand_stride);
    DataCopy(cd_g, out_d_ub, cand_stride);
    DataCopy(ci_g, out_i_ub, cand_stride);
}

template <typename T>
__aicore__ inline void adamas_merge_and_gqa_attn_impl(
    GM_ADDR q_rot_gm,         // [32, 128] T
    GM_ADDR cand_d_gm,        // [48, cand_stride] half
    GM_ADDR cand_i_gm,        // [48, cand_stride] int32_t
    GM_ADDR kv_layer_gm,      // [16, alloc_seq_len, 128] T
    GM_ADDR state_gm,         // [4] int64_t
    GM_ADDR attn_out_gm,      // [32, 128] T
    uint32_t alloc_seq_len,
    uint32_t cand_stride,     // multiple of 64 in [64 .. 4096]
    uint32_t budget,          // 2 .. 4096
    uint32_t tail_base_tile,  // 0 or >0 (used if include_cur == 0)
    uint32_t include_cur,     // 0 or 1
    float scale_val
) {
    uint32_t qh = GetBlockIdx();
    if (qh >= 32) return;
    uint32_t h = qh >> 2;
    uint32_t target_k = include_cur ? budget : (budget - 1);
    uint32_t total_cand = 6 * cand_stride; // multiple of 384 (both 128- and 64-aligned!), max 24576

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 190 * 1024);

    // Persistent UB [0 .. 4352) int32 (17.0 KB)
    LocalTensor<int32_t> sel_i  = ub.Get<int32_t>();                         // [0..4096) int32 (16 KB)
    LocalTensor<T>       q_t    = sel_i[4096].ReinterpretCast<T>();          // 128 T (256 B)
    LocalTensor<float>   q_f32  = sel_i[4160].ReinterpretCast<float>();      // 128 float (512 B)
    LocalTensor<int64_t> pos_ub = sel_i[4288].ReinterpretCast<int64_t>();    // 4 int64 (32 B)

    // Phase 1 Scratch UB [4352 .. 45440) int32 (160.5 KB)
    LocalTensor<half>    cd_loc    = sel_i[4352].ReinterpretCast<half>();    // 24576 half (48 KB)
    LocalTensor<int32_t> ci_loc    = sel_i[16640];                           // 24576 int32 (96 KB)
    LocalTensor<float>   chunk_f32 = sel_i[41216].ReinterpretCast<float>();  // 2048 float (8 KB) / 4096 half
    LocalTensor<int32_t> tmp_i     = sel_i[43264];                           // 2048 int32 (8 KB)
    LocalTensor<uint8_t> cmp_m     = sel_i[45312].ReinterpretCast<uint8_t>(); // 512 uint8 (512 B)

    GlobalTensor<half>    cd_g;
    GlobalTensor<int32_t> ci_g;
    GlobalTensor<T>       q_g;
    GlobalTensor<int64_t> pos_g;
    cd_g.SetGlobalBuffer((__gm__ half*)cand_d_gm + (uint64_t)(h * 6) * cand_stride, total_cand);
    ci_g.SetGlobalBuffer((__gm__ int32_t*)cand_i_gm + (uint64_t)(h * 6) * cand_stride, total_cand);
    q_g.SetGlobalBuffer((__gm__ T*)q_rot_gm + (uint64_t)qh * 128, 128);
    pos_g.SetGlobalBuffer((__gm__ int64_t*)state_gm, 4);

    DataCopy(cd_loc, cd_g, total_cand);
    DataCopy(ci_loc, ci_g, total_cand);
    DataCopy(q_t, q_g, 128);
    DataCopy(pos_ub, pos_g, 4);
    PipeBarrier<PIPE_ALL>();

    __ubuf__ int64_t* state_ptr = (__ubuf__ int64_t*)pos_ub.GetPhyAddr();
    int32_t cur_write_pos = (tail_base_tile == 0)
        ? (int32_t)state_ptr[0]
        : (int32_t)((tail_base_tile << 8) + (uint32_t)state_ptr[1]);

    GatherMaskParams compactParams = {1, 1, 8, 8};
    uint64_t dummyCnt = 0;
    LocalTensor<half> tmp_md = chunk_f32.ReinterpretCast<half>();

    int32_t lo = 0, hi = 384;
    {
        uint64_t sum_cnt = 0;
        for (uint32_t cs = 0; cs < total_cand; cs += 4096) {
            uint32_t clen = total_cand - cs;
            if (clen > 4096) clen = 4096;
            Compares(cmp_m, cd_loc[cs], (half)128.0f, CMPMODE::LE, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(tmp_md, cd_loc[cs], cmp_m.ReinterpretCast<uint16_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            sum_cnt += (uint64_t)GetGatherMaskRemainCount();
        }
        if (sum_cnt >= target_k) hi = 128;
        else lo = 129;
    }

    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        half hval = (half)(float)mid;
        uint64_t sum_cnt = 0;
        for (uint32_t cs = 0; cs < total_cand; cs += 4096) {
            uint32_t clen = total_cand - cs;
            if (clen > 4096) clen = 4096;
            Compares(cmp_m, cd_loc[cs], hval, CMPMODE::LE, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(tmp_md, cd_loc[cs], cmp_m.ReinterpretCast<uint16_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            sum_cnt += (uint64_t)GetGatherMaskRemainCount();
        }
        if (sum_cnt >= target_k) hi = mid;
        else lo = mid + 1;
    }
    int32_t thresh = lo;

    __ubuf__ int32_t* si_ptr = (__ubuf__ int32_t*)sel_i.GetPhyAddr();
    __ubuf__ int32_t* ti_ptr = (__ubuf__ int32_t*)tmp_i.GetPhyAddr();
    uint32_t w = 0;

    if (thresh > 0) {
        float lt_f = (float)(thresh - 1);
        for (uint32_t cs = 0; cs < total_cand && w < target_k; cs += 2048) {
            uint32_t clen = total_cand - cs;
            if (clen > 2048) clen = 2048;
            Cast(chunk_f32, cd_loc[cs], RoundMode::CAST_NONE, clen);
            PipeBarrier<PIPE_V>();
            Compares(cmp_m, chunk_f32, lt_f, CMPMODE::LE, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(tmp_i, ci_loc[cs], cmp_m.ReinterpretCast<uint32_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            uint32_t cnt = (uint32_t)GetGatherMaskRemainCount();
            uint32_t take = (w + cnt > target_k) ? (target_k - w) : cnt;
            for (uint32_t k = 0; k < take; ++k) {
                si_ptr[w++] = ti_ptr[k];
            }
        }
    }

    if (w < target_k) {
        float eq_f = (float)thresh;
        for (uint32_t cs = 0; cs < total_cand && w < target_k; cs += 2048) {
            uint32_t clen = total_cand - cs;
            if (clen > 2048) clen = 2048;
            Cast(chunk_f32, cd_loc[cs], RoundMode::CAST_NONE, clen);
            PipeBarrier<PIPE_V>();
            Compares(cmp_m, chunk_f32, eq_f, CMPMODE::EQ, clen);
            PipeBarrier<PIPE_V>();
            GatherMask(tmp_i, ci_loc[cs], cmp_m.ReinterpretCast<uint32_t>(), true, clen, compactParams, dummyCnt);
            ResetMask();
            PipeBarrier<PIPE_ALL>();
            uint32_t cnt = (uint32_t)GetGatherMaskRemainCount();
            uint32_t take = (w + cnt > target_k) ? (target_k - w) : cnt;
            for (uint32_t k = 0; k < take; ++k) {
                si_ptr[w++] = ti_ptr[k];
            }
        }
    }

    if (include_cur == 0) {
        si_ptr[w++] = cur_write_pos;
    }
    uint32_t actual_k = (w > 0) ? w : 1;
    if (w == 0) {
        si_ptr[0] = cur_write_pos;
    }
    PipeBarrier<PIPE_ALL>();

    // Phase 2: Exact FP32 GQA Attention over sel_i[0 .. actual_k) (reusing UB [4352 .. 30464))
    LocalTensor<float> scores   = sel_i[4352].ReinterpretCast<float>();   // 4096 float (16 KB)
    LocalTensor<float> probs    = sel_i[8448].ReinterpretCast<float>();   // 4096 float (16 KB)
    LocalTensor<float> out_acc  = sel_i[12544].ReinterpretCast<float>();  // 1024 float (4 KB)
    LocalTensor<float> red_tmp  = sel_i[13568].ReinterpretCast<float>();  // 512 float (2 KB)
    LocalTensor<T>     k_chunk  = sel_i[14080].ReinterpretCast<T>();      // 8192 T (16 KB)
    LocalTensor<T>     v_chunk  = sel_i[18176].ReinterpretCast<T>();      // 8192 T (16 KB)
    LocalTensor<float> work_f32 = sel_i[22272].ReinterpretCast<float>();  // 8192 float (32 KB)

    uint32_t n_chunks = (actual_k + 63) >> 6;
    uint32_t k_aligned = n_chunks << 6;

    GlobalTensor<T> k_src_gm;
    GlobalTensor<T> v_src_gm;
    k_src_gm.SetGlobalBuffer((__gm__ T*)kv_layer_gm + (uint64_t)h * alloc_seq_len * 128, (uint64_t)alloc_seq_len * 128);
    v_src_gm.SetGlobalBuffer((__gm__ T*)kv_layer_gm + (uint64_t)(8 + h) * alloc_seq_len * 128, (uint64_t)alloc_seq_len * 128);

    Cast(q_f32, q_t, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    Muls(q_f32, q_f32, scale_val, 128);
    Duplicate(out_acc, 0.0f, 1024);
    PipeBarrier<PIPE_ALL>();

    BinaryRepeatParams mulQParams = {1, 1, 1, 16, 16, 0};
    BinaryRepeatParams addHalfParams = {1, 1, 1, 16, 16, 16};

    for (uint32_t c = 0; c < n_chunks; ++c) {
        uint32_t base_idx = c << 6;
        uint32_t valid_c = actual_k - base_idx;
        if (valid_c > 64) valid_c = 64;
        if (valid_c < 64) {
            Duplicate(k_chunk.template ReinterpretCast<int16_t>(), (int16_t)0, 8192);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t t = 0; t < valid_c; ++t) {
            uint64_t tok = (uint64_t)(uint32_t)si_ptr[base_idx + t];
            DataCopy(k_chunk[t * 128], k_src_gm[tok * 128], 128);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(work_f32, k_chunk, RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_V>();
        Mul(work_f32[0],  work_f32[0],  q_f32[0],  64, 64, mulQParams);
        Mul(work_f32[64], work_f32[64], q_f32[64], 64, 64, mulQParams);
        PipeBarrier<PIPE_V>();
        Add(work_f32[0], work_f32[0], work_f32[64], 64, 64, addHalfParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(scores[base_idx], work_f32[0], 64, 64, 1, 1, 16);
        PipeBarrier<PIPE_V>();
    }

    if (actual_k < k_aligned) {
        PipeBarrier<PIPE_ALL>();
        __ubuf__ float* s_ptr = (__ubuf__ float*)scores.GetPhyAddr();
        for (uint32_t i = actual_k; i < k_aligned; ++i) {
            s_ptr[i] = -1.0e30f;
        }
        PipeBarrier<PIPE_ALL>();
    }

    ReduceMax<float>(red_tmp, scores, red_tmp[64], k_aligned, false);
    PipeBarrier<PIPE_ALL>();
    float max_s = red_tmp.GetValue(0);
    Adds(scores, scores, -max_s, k_aligned);
    PipeBarrier<PIPE_V>();
    Exp(probs, scores, k_aligned);
    PipeBarrier<PIPE_V>();
    ReduceSum<float>(red_tmp, probs, red_tmp[64], k_aligned);
    PipeBarrier<PIPE_ALL>();
    float inv_sum = 1.0f / red_tmp.GetValue(0);
    Muls(probs, probs, inv_sum, k_aligned);
    PipeBarrier<PIPE_ALL>();

    __ubuf__ float* p_ptr = (__ubuf__ float*)probs.GetPhyAddr();
    float p_loc[64];

    for (uint32_t c = 0; c < n_chunks; ++c) {
        uint32_t base_idx = c << 6;
        uint32_t valid_c = actual_k - base_idx;
        if (valid_c > 64) valid_c = 64;
        if (valid_c < 64) {
            Duplicate(v_chunk.template ReinterpretCast<int16_t>(), (int16_t)0, 8192);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t t = 0; t < valid_c; ++t) {
            p_loc[t] = p_ptr[base_idx + t];
            uint64_t tok = (uint64_t)(uint32_t)si_ptr[base_idx + t];
            DataCopy(v_chunk[t * 128], v_src_gm[tok * 128], 128);
        }
        for (uint32_t t = valid_c; t < 64; ++t) {
            p_loc[t] = 0.0f;
        }
        PipeBarrier<PIPE_ALL>();
        Cast(work_f32, v_chunk, RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < 64; t += 8) {
            for (uint32_t k = 0; k < 8; ++k) {
                if (t + k < valid_c) {
                    Axpy(out_acc[k * 128], work_f32[(t + k) * 128], p_loc[t + k], 128);
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }
    Add(out_acc[0], out_acc[0], out_acc[512], 512);
    PipeBarrier<PIPE_V>();
    Add(out_acc[0], out_acc[0], out_acc[256], 256);
    PipeBarrier<PIPE_V>();
    Add(out_acc[0], out_acc[0], out_acc[128], 128);
    PipeBarrier<PIPE_V>();

    Cast(q_t, out_acc[0], RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<T> out_g;
    out_g.SetGlobalBuffer((__gm__ T*)attn_out_gm + (uint64_t)qh * 128, 128);
    DataCopy(out_g, q_t, 128);
}

extern "C" __global__ __aicore__ void adamas_2bit_fused_stage1_fp16(
    GM_ADDR qkv_gm, GM_ADDR cos_gm, GM_ADDR sin_gm, GM_ADDR q_rot_out_gm,
    GM_ADDR kv_layer_gm, GM_ADDR kcode_gm, GM_ADDR static_tables_gm, GM_ADDR state_gm,
    GM_ADDR cand_d_gm, GM_ADDR cand_i_gm, GM_ADDR qk_norm_gm,
    uint32_t alloc_seq_len, uint32_t max_tiles, uint32_t cand_stride,
    uint32_t target_k, uint32_t tail_base_tile, uint32_t include_cur, float qk_norm_eps
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_2bit_stage1_impl<half>(
        qkv_gm, cos_gm, sin_gm, q_rot_out_gm, kv_layer_gm, kcode_gm,
        static_tables_gm, state_gm, cand_d_gm, cand_i_gm, qk_norm_gm,
        alloc_seq_len, max_tiles, cand_stride, target_k, tail_base_tile, include_cur, qk_norm_eps
    );
}

extern "C" __global__ __aicore__ void adamas_merge_and_gqa_attn_fp16(
    GM_ADDR q_rot_gm, GM_ADDR cand_d_gm, GM_ADDR cand_i_gm,
    GM_ADDR kv_layer_gm, GM_ADDR state_gm, GM_ADDR attn_out_gm,
    uint32_t alloc_seq_len, uint32_t cand_stride, uint32_t budget,
    uint32_t tail_base_tile, uint32_t include_cur, float scale_val
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_merge_and_gqa_attn_impl<half>(
        q_rot_gm, cand_d_gm, cand_i_gm, kv_layer_gm, state_gm, attn_out_gm,
        alloc_seq_len, cand_stride, budget, tail_base_tile, include_cur, scale_val
    );
}

extern "C" __global__ __aicore__ void adamas_2bit_fused_stage1_bf16(
    GM_ADDR qkv_gm, GM_ADDR cos_gm, GM_ADDR sin_gm, GM_ADDR q_rot_out_gm,
    GM_ADDR kv_layer_gm, GM_ADDR kcode_gm, GM_ADDR static_tables_gm, GM_ADDR state_gm,
    GM_ADDR cand_d_gm, GM_ADDR cand_i_gm, GM_ADDR qk_norm_gm,
    uint32_t alloc_seq_len, uint32_t max_tiles, uint32_t cand_stride,
    uint32_t target_k, uint32_t tail_base_tile, uint32_t include_cur, float qk_norm_eps
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_2bit_stage1_impl<bfloat16_t>(
        qkv_gm, cos_gm, sin_gm, q_rot_out_gm, kv_layer_gm, kcode_gm,
        static_tables_gm, state_gm, cand_d_gm, cand_i_gm, qk_norm_gm,
        alloc_seq_len, max_tiles, cand_stride, target_k, tail_base_tile, include_cur, qk_norm_eps
    );
}

extern "C" __global__ __aicore__ void adamas_merge_and_gqa_attn_bf16(
    GM_ADDR q_rot_gm, GM_ADDR cand_d_gm, GM_ADDR cand_i_gm,
    GM_ADDR kv_layer_gm, GM_ADDR state_gm, GM_ADDR attn_out_gm,
    uint32_t alloc_seq_len, uint32_t cand_stride, uint32_t budget,
    uint32_t tail_base_tile, uint32_t include_cur, float scale_val
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_merge_and_gqa_attn_impl<bfloat16_t>(
        q_rot_gm, cand_d_gm, cand_i_gm, kv_layer_gm, state_gm, attn_out_gm,
        alloc_seq_len, cand_stride, budget, tail_base_tile, include_cur, scale_val
    );
}

/*
 * Helper kernel for appending a single rotated key [8, 128] into kcode_gm when seqlen <= budget
 * (NPUGraph-safe static shape, 8 AIV blocks).
 */
template <typename T>
__aicore__ inline void adamas_append_kcode_only_impl(
    GM_ADDR k_rot_gm,         // [8, 128] T
    GM_ADDR kcode_gm,         // [8, max_tiles, 32, 256] uint8_t
    GM_ADDR static_tables_gm, // [13440] int32_t
    GM_ADDR pos_gm,           // [4] int64_t
    uint32_t max_tiles
) {
    uint32_t h = GetBlockIdx();
    if (h >= 8) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);

    LocalTensor<uint32_t> fwht_perm = ub.Get<uint32_t>();                         // 4480 uint32
    LocalTensor<float>    fwht_sign = fwht_perm[4480].ReinterpretCast<float>();   // 4480 float
    LocalTensor<T>        k_t       = fwht_perm[8960].ReinterpretCast<T>();       // 128 T
    LocalTensor<float>    x_f32     = k_t[128].template ReinterpretCast<float>(); // 128 float
    LocalTensor<float>    t0_f32    = x_f32[128];                                 // 128 float
    LocalTensor<float>    t1_f32    = t0_f32[128];                                // 128 float
    LocalTensor<uint8_t>  m_gt0     = t1_f32[128].ReinterpretCast<uint8_t>();     // 768 uint8
    LocalTensor<uint8_t>  kt_full   = m_gt0[1024];                                // 8192 uint8
    LocalTensor<int64_t>  pos_ub    = kt_full[8192].ReinterpretCast<int64_t>();   // 4 int64

    GlobalTensor<int32_t> st_gm;
    st_gm.SetGlobalBuffer((__gm__ int32_t*)static_tables_gm, 13440);
    DataCopy(fwht_perm.ReinterpretCast<int32_t>(), st_gm[4096], 8960);

    GlobalTensor<T>       kr_g;
    GlobalTensor<int64_t> pos_g;
    kr_g.SetGlobalBuffer((__gm__ T*)k_rot_gm + (uint64_t)h * 128, 128);
    pos_g.SetGlobalBuffer((__gm__ int64_t*)pos_gm, 4);
    DataCopy(k_t, kr_g, 128);
    DataCopy(pos_ub, pos_g, 4);
    PipeBarrier<PIPE_ALL>();
    uint32_t pos = (uint32_t)(*((__ubuf__ int64_t*)pos_ub.GetPhyAddr()));

    Cast(x_f32, k_t, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    for (uint32_t st = 0; st < 7; ++st) {
        Gather(t0_f32, x_f32, fwht_perm[st * 640], (uint32_t)0, 128);
        Mul(t1_f32, x_f32, fwht_sign[st * 640], 128);
        PipeBarrier<PIPE_V>();
        Add(x_f32, t0_f32, t1_f32, 128);
        PipeBarrier<PIPE_V>();
    }
    Muls(x_f32, x_f32, 0.08837890625f, 128);
    PipeBarrier<PIPE_V>();
    Cast(k_t, x_f32, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    Cast(x_f32, k_t, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();

    Compares(m_gt0[0],   x_f32, AdamasDtypeTraits<T>::TH_K0, CMPMODE::GT, 128);
    Compares(m_gt0[256], x_f32, 0.0f,                        CMPMODE::GT, 128);
    Compares(m_gt0[512], x_f32, AdamasDtypeTraits<T>::TH_K2, CMPMODE::GT, 128);
    PipeBarrier<PIPE_ALL>();

    __ubuf__ uint32_t* kb0 = (__ubuf__ uint32_t*)m_gt0[0].GetPhyAddr();
    __ubuf__ uint32_t* kb1 = (__ubuf__ uint32_t*)m_gt0[256].GetPhyAddr();
    __ubuf__ uint32_t* kb2 = (__ubuf__ uint32_t*)m_gt0[512].GetPhyAddr();
    uint32_t k_b0[4], k_b1[4], k_b2[4];
    for (int w = 0; w < 4; ++w) {
        k_b0[w] = kb0[w]; k_b1[w] = kb1[w]; k_b2[w] = kb2[w];
    }

    uint32_t k_tile_idx = pos >> 8;
    uint32_t k_lane = pos & 255;
    GlobalTensor<uint8_t> kc_gm;
    kc_gm.SetGlobalBuffer((__gm__ uint8_t*)kcode_gm + ((uint64_t)h * max_tiles + k_tile_idx) * 8192, 8192);
    DataCopy(kt_full, kc_gm, 8192);
    PipeBarrier<PIPE_ALL>();
    __ubuf__ uint8_t* ktp = (__ubuf__ uint8_t*)kt_full.GetPhyAddr();
    for (uint32_t m = 0; m < 32; ++m) {
        uint32_t bit_base = m * 4;
        uint32_t w = bit_base >> 5;
        uint32_t sh = bit_base & 31;
        uint8_t packed = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            uint32_t bit = sh + s;
            uint8_t c = ((k_b0[w] >> bit) & 1u) + ((k_b1[w] >> bit) & 1u) + ((k_b2[w] >> bit) & 1u);
            packed |= (uint8_t)(c << (2 * s));
        }
        ktp[m * 256 + k_lane] = packed;
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(kc_gm, kt_full, 8192);
}

extern "C" __global__ __aicore__ void adamas_append_kcode_only(
    GM_ADDR k_rot_gm, GM_ADDR kcode_gm, GM_ADDR static_tables_gm, GM_ADDR pos_gm, uint32_t max_tiles
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_append_kcode_only_impl<half>(k_rot_gm, kcode_gm, static_tables_gm, pos_gm, max_tiles);
}

extern "C" __global__ __aicore__ void adamas_append_kcode_only_bf16(
    GM_ADDR k_rot_gm, GM_ADDR kcode_gm, GM_ADDR static_tables_gm, GM_ADDR pos_gm, uint32_t max_tiles
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    adamas_append_kcode_only_impl<bfloat16_t>(k_rot_gm, kcode_gm, static_tables_gm, pos_gm, max_tiles);
}

static inline uint32_t compute_cand_stride(uint32_t budget) {
    uint32_t s = (budget <= 256u) ? 256u : ((budget + 63u) & ~63u);
    return (s > MAX_BUDGET) ? MAX_BUDGET : s;
}

extern "C" void launch_adamas_sparse_sublayer_qk(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    void* qk_norm_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val,
    float qk_norm_eps
) {
    uint32_t cand_stride = compute_cand_stride(budget);
    uint32_t target_k = include_cur ? budget : (budget - 1u);
    if (is_bf16) {
        adamas_2bit_fused_stage1_bf16<<<48, nullptr, stream>>>(
            (uint8_t*)qkv_gm, (uint8_t*)cos_gm, (uint8_t*)sin_gm,
            (uint8_t*)q_rot_buf_gm, (uint8_t*)kv_layer_gm, (uint8_t*)kcode_gm,
            (uint8_t*)static_tables_gm, (uint8_t*)state_gm,
            (uint8_t*)cand_d_gm, (uint8_t*)cand_i_gm, (uint8_t*)qk_norm_gm,
            alloc_seq_len, max_tiles, cand_stride, target_k, tail_base_tile, include_cur, qk_norm_eps
        );
        adamas_merge_and_gqa_attn_bf16<<<32, nullptr, stream>>>(
            (uint8_t*)q_rot_buf_gm, (uint8_t*)cand_d_gm, (uint8_t*)cand_i_gm,
            (uint8_t*)kv_layer_gm, (uint8_t*)state_gm, (uint8_t*)attn_out_gm,
            alloc_seq_len, cand_stride, budget, tail_base_tile, include_cur, scale_val
        );
    } else {
        adamas_2bit_fused_stage1_fp16<<<48, nullptr, stream>>>(
            (uint8_t*)qkv_gm, (uint8_t*)cos_gm, (uint8_t*)sin_gm,
            (uint8_t*)q_rot_buf_gm, (uint8_t*)kv_layer_gm, (uint8_t*)kcode_gm,
            (uint8_t*)static_tables_gm, (uint8_t*)state_gm,
            (uint8_t*)cand_d_gm, (uint8_t*)cand_i_gm, (uint8_t*)qk_norm_gm,
            alloc_seq_len, max_tiles, cand_stride, target_k, tail_base_tile, include_cur, qk_norm_eps
        );
        adamas_merge_and_gqa_attn_fp16<<<32, nullptr, stream>>>(
            (uint8_t*)q_rot_buf_gm, (uint8_t*)cand_d_gm, (uint8_t*)cand_i_gm,
            (uint8_t*)kv_layer_gm, (uint8_t*)state_gm, (uint8_t*)attn_out_gm,
            alloc_seq_len, cand_stride, budget, tail_base_tile, include_cur, scale_val
        );
    }
}

extern "C" void launch_adamas_sparse_sublayer(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    float scale_val
) {
    launch_adamas_sparse_sublayer_qk(
        stream, qkv_gm, cos_gm, sin_gm, q_rot_buf_gm, kv_layer_gm, kcode_gm,
        static_tables_gm, pos_gm, cand_d_gm, cand_i_gm, attn_out_gm, nullptr,
        alloc_seq_len, max_tiles, budget, 0u, 0u, 0u, scale_val, 1e-6f
    );
}

extern "C" void launch_adamas_sparse_sublayer_ex(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val
) {
    launch_adamas_sparse_sublayer_qk(
        stream, qkv_gm, cos_gm, sin_gm, q_rot_buf_gm, kv_layer_gm, kcode_gm,
        static_tables_gm, state_gm, cand_d_gm, cand_i_gm, attn_out_gm, nullptr,
        alloc_seq_len, max_tiles, budget, tail_base_tile, include_cur, is_bf16, scale_val, 1e-6f
    );
}

extern "C" void launch_adamas_append_kcode(
    void* stream,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles
) {
    adamas_append_kcode_only<<<8, nullptr, stream>>>(
        (uint8_t*)k_rot_gm, (uint8_t*)kcode_gm,
        (uint8_t*)static_tables_gm, (uint8_t*)pos_gm,
        max_tiles
    );
}

extern "C" void launch_adamas_append_kcode_ex(
    void* stream,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles,
    uint32_t is_bf16
) {
    if (is_bf16) {
        adamas_append_kcode_only_bf16<<<8, nullptr, stream>>>(
            (uint8_t*)k_rot_gm, (uint8_t*)kcode_gm,
            (uint8_t*)static_tables_gm, (uint8_t*)pos_gm,
            max_tiles
        );
    } else {
        adamas_append_kcode_only<<<8, nullptr, stream>>>(
            (uint8_t*)k_rot_gm, (uint8_t*)kcode_gm,
            (uint8_t*)static_tables_gm, (uint8_t*)pos_gm,
            max_tiles
        );
    }
}

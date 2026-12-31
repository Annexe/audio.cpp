#include "ssm_scan.hpp"
#include "common.hpp"

template <int c_factor, int d_state>
static void ssm_scan_f32_group(
        const float * __restrict__ src0, const float * __restrict__ src1, const float * __restrict__ src2,
        const float * __restrict__ src3, const float * __restrict__ src4, const float * __restrict__ src5,
        const int32_t * __restrict__ src6, float * __restrict__ dst,
        const int src0_nb2, const int src0_nb3, const int src1_nb2, const int src1_nb3,
        const int src2_nb1, const int src2_nb2, const int src3_nb1,
        const int src4_nb2, const int src4_nb3, const int src5_nb2, const int src5_nb3,
        const int64_t s_off, const int64_t n_head, const int64_t d_head, const int64_t n_group, const int64_t n_tok,
        const sycl::nd_item<2> & item) {

    const int lane     = item.get_local_id(1) % WARP_SIZE;
    const int warp     = item.get_local_id(1) / WARP_SIZE;
    const int warp_idx = item.get_group(1) * c_factor + warp;
    const int seq_idx  = item.get_group(0);

    const int head_idx = warp_idx / d_head;
    const int head_off = (warp_idx % d_head) * sizeof(float);
    const int group_off = (head_idx / (n_head / n_group)) * d_state * sizeof(float);

    const float * s0_warp = (const float *) ((const char *) src0 + src6[seq_idx] * src0_nb3 + head_idx * src0_nb2 + head_off * d_state);
    const float * x_warp  = (const float *) ((const char *) src1 + (seq_idx * src1_nb3) + (warp_idx * sizeof(float)));
    const float * dt_warp = (const float *) ((const char *) src2 + (seq_idx * src2_nb2) + head_idx * sizeof(float));
    const float * A_warp  = (const float *) ((const char *) src3 + head_idx * src3_nb1);
    const float * B_warp  = (const float *) ((const char *) src4 + (seq_idx * src4_nb3) + (group_off));
    const float * C_warp  = (const float *) ((const char *) src5 + (seq_idx * src5_nb3) + (group_off));
    float *       y_warp  = dst + (seq_idx * n_tok * n_head * d_head) + warp_idx;
    float *       s_warp  = (float *) ((char *) dst + s_off + seq_idx * src0_nb3 + head_idx * src0_nb2 + head_off * d_state);

    const int stride_x  = src1_nb2 / sizeof(float);
    const int stride_dt = src2_nb1 / sizeof(float);
    const int stride_B  = src4_nb2 / sizeof(float);
    const int stride_C  = src5_nb2 / sizeof(float);
    const int stride_y  = n_head * d_head;

    float state[c_factor];
    float state_sum = 0.0f;

#pragma unroll
    for (int j = 0; j < c_factor; j++) {
        state[j] = s0_warp[WARP_SIZE * j + lane];
    }

    for (int64_t i = 0; i < n_tok; i++) {
        const float dt_val = dt_warp[i * stride_dt];
        const float dt_soft_plus = (dt_val <= 20.0f ? sycl::log1p(sycl::exp(dt_val)) : dt_val);

        state_sum = 0.0f;
        const float dA   = sycl::exp(dt_soft_plus * A_warp[0]);
        const float x_dt = x_warp[i * stride_x] * dt_soft_plus;
#pragma unroll
        for (int j = 0; j < c_factor; j++) {
            const float B_val = B_warp[i * stride_B + WARP_SIZE * j + lane];
            const float C_val = C_warp[i * stride_C + WARP_SIZE * j + lane];
            state[j] = (state[j] * dA) + (B_val * x_dt);
            state_sum += state[j] * C_val;
        }

        state_sum = warp_reduce_sum<WARP_SIZE>(state_sum);

        if (lane == 0) {
            y_warp[i * stride_y] = state_sum;
        }
    }

#pragma unroll
    for (int j = 0; j < c_factor; j++) {
        s_warp[WARP_SIZE * j + lane] = state[j];
    }
}

static void ssm_scan_f32_sycl(
        const float * src0, const float * src1, const float * src2, const float * src3,
        const float * src4, const float * src5, const int32_t * src6, float * dst,
        const int src0_nb2, const int src0_nb3, const int src1_nb2, const int src1_nb3, const int src2_nb1,
        const int src2_nb2, const int src3_nb1, const int src4_nb2, const int src4_nb3, const int src5_nb2,
        const int src5_nb3, const int64_t s_off, const int64_t d_state, const int64_t head_dim,
        const int64_t n_head, const int64_t n_group, const int64_t n_tok, const int64_t n_seq,
        dpct::queue_ptr stream) {

    // NOTE: if you change conditions here, be sure to update the corresponding supports_op condition!
    GGML_ASSERT(src3_nb1 == sizeof(float));
    if (d_state == 128) {
        constexpr int threads   = 128;
        constexpr int num_warps = threads / WARP_SIZE;
        const sycl::range<2> grid(n_seq, (n_head * head_dim + num_warps - 1) / num_warps);
        const sycl::range<2> block(1, threads);
        stream->parallel_for(
            sycl::nd_range<2>(grid * block, block),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                ssm_scan_f32_group<128 / WARP_SIZE, 128>(
                    src0, src1, src2, src3, src4, src5, src6, dst,
                    src0_nb2, src0_nb3, src1_nb2, src1_nb3, src2_nb1, src2_nb2, src3_nb1,
                    src4_nb2, src4_nb3, src5_nb2, src5_nb3, s_off, n_head, head_dim, n_group, n_tok, item);
            });
    } else if (d_state == 256) {
        constexpr int threads   = 256;
        constexpr int num_warps = threads / WARP_SIZE;
        const sycl::range<2> grid(n_seq, (n_head * head_dim + num_warps - 1) / num_warps);
        const sycl::range<2> block(1, threads);
        stream->parallel_for(
            sycl::nd_range<2>(grid * block, block),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                ssm_scan_f32_group<256 / WARP_SIZE, 256>(
                    src0, src1, src2, src3, src4, src5, src6, dst,
                    src0_nb2, src0_nb3, src1_nb2, src1_nb3, src2_nb1, src2_nb2, src3_nb1,
                    src4_nb2, src4_nb3, src5_nb2, src5_nb3, s_off, n_head, head_dim, n_group, n_tok, item);
            });
    } else {
        GGML_ABORT("ssm_scan: unsupported d_state (must be 128 or 256)");
    }
}

inline void ggml_sycl_op_ssm_scan(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];
    const ggml_tensor * src3 = dst->src[3];
    const ggml_tensor * src4 = dst->src[4];
    const ggml_tensor * src5 = dst->src[5];
    const ggml_tensor * src6 = dst->src[6];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src6->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t nc  = src0->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t nh  = src1->ne[1];
    const int64_t ng  = src4->ne[1];
    const int64_t n_t = src1->ne[2];
    const int64_t n_s = src1->ne[3];
    const int64_t s_off = ggml_nelements(src1) * sizeof(float);

    GGML_ASSERT(ggml_nelements(src1) + nc * nr * nh * n_s == ggml_nelements(dst));

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    ssm_scan_f32_sycl(
        static_cast<const float *>(src0->data), static_cast<const float *>(src1->data),
        static_cast<const float *>(src2->data), static_cast<const float *>(src3->data),
        static_cast<const float *>(src4->data), static_cast<const float *>(src5->data),
        static_cast<const int32_t *>(src6->data), static_cast<float *>(dst->data),
        src0->nb[2], src0->nb[3], src1->nb[2], src1->nb[3], src2->nb[1], src2->nb[2],
        src3->nb[1], src4->nb[2], src4->nb[3], src5->nb[2], src5->nb[3],
        s_off, nc, nr, nh, ng, n_t, n_s, stream);
}

void ggml_sycl_ssm_scan(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/7);
    ggml_sycl_op_ssm_scan(ctx, dst);
}

namespace {
constexpr float kMambaLog2e = 1.4426950408889634f;
constexpr float kMambaLn2   = 0.6931471805599453f;

static inline float mamba_fast_softplus(float delta) {
    return delta <= 20.0f
        ? sycl::native::log2(1.0f + sycl::native::exp2(delta * kMambaLog2e)) * kMambaLn2
        : delta;
}

static inline float mamba_fast_silu(float z) {
    return z * sycl::native::recip(1.0f + sycl::native::exp2(-z * kMambaLog2e));
}

template <int TILE_T, int TILE_C>
static void launch_compute_dt_slm(
    sycl::queue & q,
    const char * projected_bytes,
    const float * dt_w,
    const float * dt_bias,
    float * dt_buf,
    int64_t C,
    int64_t T,
    int64_t S,
    int64_t R,
    int64_t proj_nb1,
    int64_t proj_nb2
) {
    const int64_t nt = (T + TILE_T - 1) / TILE_T;
    const int64_t nc = (C + TILE_C - 1) / TILE_C;
    const int64_t total_t = S * nt;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> smem_p(sycl::range<1>(TILE_T * R), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_t), static_cast<size_t>(nc * TILE_C)),
                              sycl::range<2>(1, static_cast<size_t>(TILE_C))),
            [=](sycl::nd_item<2> item) {
                const int64_t g0  = static_cast<int64_t>(item.get_group(0));
                const int64_t seq = g0 / nt;
                const int64_t t0  = (g0 % nt) * TILE_T;
                const int64_t lid = static_cast<int64_t>(item.get_local_id(1));
                const int64_t ch  = static_cast<int64_t>(item.get_global_id(1));
                const char * proj_seq = projected_bytes + seq * proj_nb2;
                const int64_t total_elems = TILE_T * R;
                for (int64_t i = lid; i < total_elems; i += TILE_C) {
                    const int64_t tt = i / R;
                    const int64_t k  = i % R;
                    const int64_t t  = t0 + tt;
                    if (t < T) {
                        const float * p = reinterpret_cast<const float *>(proj_seq + t * proj_nb1);
                        smem_p[i] = p[k];
                    } else {
                        smem_p[i] = 0.0f;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (ch >= C) {
                    return;
                }
                const float * dw_ch = dt_w + ch * R;
                const float b = dt_bias[ch];
                float d[TILE_T];
                #pragma unroll
                for (int j = 0; j < TILE_T; ++j) {
                    d[j] = b;
                }
                for (int64_t k = 0; k < R; ++k) {
                    const float w = dw_ch[k];
                    #pragma unroll
                    for (int j = 0; j < TILE_T; ++j) {
                        d[j] = sycl::fma(w, smem_p[j * R + k], d[j]);
                    }
                }
                const int64_t seq_off = seq * T;
                #pragma unroll
                for (int j = 0; j < TILE_T; ++j) {
                    const int64_t t = t0 + j;
                    if (t < T) {
                        dt_buf[(seq_off + t) * C + ch] = mamba_fast_softplus(d[j]);
                    }
                }
            });
    });
}

static void launch_compute_dt_direct(
    sycl::queue & q,
    const char * projected_bytes,
    const float * dt_w,
    const float * dt_bias,
    float * dt_buf,
    int64_t C,
    int64_t T,
    int64_t S,
    int64_t R,
    int64_t proj_nb1,
    int64_t proj_nb2
) {
    const int64_t total = S * T * C;
    constexpr int64_t WG = 128;
    const int64_t needed = (total + WG - 1) / WG;
    const int64_t groups = needed < 65535 ? needed : 65535;
    const int64_t stride = groups * WG;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(stride)),
                          sycl::range<1>(static_cast<size_t>(WG))),
        [=](sycl::nd_item<1> item) {
            for (int64_t idx = static_cast<int64_t>(item.get_global_id(0)); idx < total; idx += stride) {
                const int64_t ch  = idx % C;
                const int64_t tmp = idx / C;
                const int64_t t   = tmp % T;
                const int64_t seq = tmp / T;
                const float * p = reinterpret_cast<const float *>(projected_bytes + seq * proj_nb2 + t * proj_nb1);
                const float * dw_ch = dt_w + ch * R;
                float delta = dt_bias[ch];
                for (int64_t k = 0; k < R; ++k) {
                    delta = sycl::fma(dw_ch[k], p[k], delta);
                }
                dt_buf[idx] = mamba_fast_softplus(delta);
            }
        });
}

template <int CHUNK>
static void launch_mamba1_d16_chunked(
    sycl::queue & q,
    const char * initial_bytes,
    const char * x_bytes,
    const char * projected_bytes,
    const float * A,
    const int32_t * ids,
    const float * D,
    const char * gate_bytes,
    const float * dt_buf,
    float * buf_a,
    float * buf_b,
    float * buf_s,
    float * output,
    float * final_state,
    int64_t C,
    int64_t T,
    int64_t S,
    int64_t R,
    int64_t decay_stride,
    int64_t init_nb2,
    int64_t init_nb3,
    int64_t x_nb2,
    int64_t x_nb3,
    int64_t proj_nb1,
    int64_t proj_nb2,
    int64_t gate_nb1,
    int64_t gate_nb2
) {
    constexpr int DS = 16;
    constexpr int64_t WG = 128;
    const int64_t K = (T + CHUNK - 1) / CHUNK;
    const int64_t total_ch = S * C;
    const int64_t total_chunks = total_ch * K;
    const int64_t g1 = (total_chunks + WG - 1) / WG;
    const int64_t g2 = (total_ch + WG - 1) / WG;

    // Pass 1: per (seq, ck, ch) affine summary (a, b) with ch innermost for coalescing
    // and uniform scalar broadcasts of projected B/C across subgroups.
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(g1 * WG)),
                          sycl::range<1>(static_cast<size_t>(WG))),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t gidx = static_cast<int64_t>(item.get_global_id(0));
            if (gidx >= total_chunks) {
                return;
            }
            const int64_t ch  = gidx % C;
            const int64_t tmp = gidx / C;
            const int64_t ck  = tmp % K;
            const int64_t seq = tmp / K;
            const int64_t t0  = ck * CHUNK;
            const int64_t t1  = (t0 + CHUNK < T) ? (t0 + CHUNK) : T;

            const float * a_ch = A + ch * decay_stride;
            float aa[DS], ba[DS], dl[DS];
            #pragma unroll
            for (int n = 0; n < DS; ++n) {
                aa[n] = 1.0f;
                ba[n] = 0.0f;
                dl[n] = a_ch[decay_stride == 1 ? 0 : n] * kMambaLog2e;
            }

            const char *  x_seq  = x_bytes + seq * x_nb3 + ch * sizeof(float);
            const char *  p_seq  = projected_bytes + seq * proj_nb2;
            const float * dt_seq = dt_buf + seq * T * C + ch;

            for (int64_t t = t0; t < t1; ++t) {
                const float dt  = dt_seq[t * C];
                const float inj = (*reinterpret_cast<const float *>(x_seq + t * x_nb2)) * dt;
                const float * p_b = reinterpret_cast<const float *>(p_seq + t * proj_nb1) + R;
                #pragma unroll
                for (int n = 0; n < DS; ++n) {
                    const float f = sycl::native::exp2(dt * dl[n]);
                    aa[n] *= f;
                    ba[n] = sycl::fma(ba[n], f, p_b[n] * inj);
                }
            }

            const int64_t base_off = (seq * K + ck) * DS * C + ch;
            #pragma unroll
            for (int n = 0; n < DS; ++n) {
                const int64_t off = base_off + n * C;
                buf_a[off] = aa[n];
                buf_b[off] = ba[n];
            }
        });

    // Pass 2: scan K chunk summaries per (seq, ch) in registers -> buf_s + final_state
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(g2 * WG)),
                          sycl::range<1>(static_cast<size_t>(WG))),
        [=](sycl::nd_item<1> item) {
            const int64_t gch = static_cast<int64_t>(item.get_global_id(0));
            if (gch >= total_ch) {
                return;
            }
            const int64_t ch   = gch % C;
            const int64_t seq  = gch / C;
            const int64_t slot = static_cast<int64_t>(ids[seq]);
            const float * init_p = reinterpret_cast<const float *>(
                initial_bytes + slot * init_nb3 + ch * init_nb2);

            float st[DS];
            #pragma unroll
            for (int n = 0; n < DS; ++n) {
                st[n] = init_p[n];
            }
            for (int64_t ck = 0; ck < K; ++ck) {
                const int64_t base_off = (seq * K + ck) * DS * C + ch;
                #pragma unroll
                for (int n = 0; n < DS; ++n) {
                    const int64_t off = base_off + n * C;
                    buf_s[off] = st[n];
                    st[n] = sycl::fma(st[n], buf_a[off], buf_b[off]);
                }
            }
            float * st_dst = final_state + (seq * C + ch) * DS;
            #pragma unroll
            for (int n = 0; n < DS; ++n) {
                st_dst[n] = st[n];
            }
        });

    // Pass 3: replay all chunks in parallel and write gated output
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(g1 * WG)),
                          sycl::range<1>(static_cast<size_t>(WG))),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t gidx = static_cast<int64_t>(item.get_global_id(0));
            if (gidx >= total_chunks) {
                return;
            }
            const int64_t ch  = gidx % C;
            const int64_t tmp = gidx / C;
            const int64_t ck  = tmp % K;
            const int64_t seq = tmp / K;
            const int64_t t0  = ck * CHUNK;
            const int64_t t1  = (t0 + CHUNK < T) ? (t0 + CHUNK) : T;

            const float * a_ch = A + ch * decay_stride;
            const int64_t base_off = (seq * K + ck) * DS * C + ch;
            float st[DS], dl[DS];
            #pragma unroll
            for (int n = 0; n < DS; ++n) {
                st[n] = buf_s[base_off + n * C];
                dl[n] = a_ch[decay_stride == 1 ? 0 : n] * kMambaLog2e;
            }
            const float skip = D[ch];
            const char *  x_seq  = x_bytes + seq * x_nb3 + ch * sizeof(float);
            const char *  p_seq  = projected_bytes + seq * proj_nb2;
            const char *  g_seq  = gate_bytes + seq * gate_nb2 + ch * sizeof(float);
            const float * dt_seq = dt_buf + seq * T * C + ch;
            float * out_seq = output + seq * T * C + ch;

            for (int64_t t = t0; t < t1; ++t) {
                const float dt  = dt_seq[t * C];
                const float smp = *reinterpret_cast<const float *>(x_seq + t * x_nb2);
                const float inj = smp * dt;
                const float * p_bc = reinterpret_cast<const float *>(p_seq + t * proj_nb1) + R;
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < DS; ++n) {
                    st[n] = sycl::fma(st[n], sycl::native::exp2(dt * dl[n]), p_bc[n] * inj);
                    sum = sycl::fma(st[n], p_bc[DS + n], sum);
                }
                const float z = *reinterpret_cast<const float *>(g_seq + t * gate_nb1);
                out_seq[t * C] = mamba_fast_silu(z) * (sum + smp * skip);
            }
        });
}

// Single-pass kernel (no chunking scratch) for short sequences or arbitrary state sizes.
template <int STATE_CAP>
static void kernel_ssm_scan_mamba1_seq(
    sycl::queue & q,
    const char * initial_bytes,
    const char * x_bytes,
    const char * projected_bytes,
    const float * A,
    const int32_t * ids,
    const float * dt_w,
    const float * dt_bias,
    const float * D,
    const char * gate_bytes,
    const float * dt_buf_opt,
    float * output,
    float * final_state,
    int64_t state_size_arg,
    int64_t channels,
    int64_t tokens,
    int64_t sequences,
    int64_t rank,
    int64_t decay_stride,
    int64_t init_nb2,
    int64_t init_nb3,
    int64_t x_nb2,
    int64_t x_nb3,
    int64_t proj_nb1,
    int64_t proj_nb2,
    int64_t gate_nb1,
    int64_t gate_nb2
) {
    const int64_t total_work = sequences * channels;
    if (total_work <= 0) {
        return;
    }
    constexpr int64_t work_group_size = 128;
    const int64_t needed_groups = (total_work + work_group_size - 1) / work_group_size;
    const int64_t num_work_groups = needed_groups < 65535 ? needed_groups : 65535;
    const int64_t grid_stride = num_work_groups * work_group_size;
    const int64_t state_size = (STATE_CAP == 16) ? 16 : state_size_arg;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_stride)),
                          sycl::range<1>(static_cast<size_t>(work_group_size))),
        [=](sycl::nd_item<1> item) {
            for (int64_t idx = static_cast<int64_t>(item.get_global_id(0));
                 idx < total_work;
                 idx += grid_stride) {
                const int64_t ch   = idx % channels;
                const int64_t seq  = idx / channels;
                const int64_t slot = static_cast<int64_t>(ids[seq]);
                const float * init_ptr = reinterpret_cast<const float *>(
                    initial_bytes + slot * init_nb3 + ch * init_nb2);
                const float * dw_ch = dt_w + ch * rank;
                const float * a_ch  = A + ch * decay_stride;
                const float   b_dt  = dt_bias[ch];
                const float   skip  = D[ch];

                const char *  x_seq    = x_bytes + seq * x_nb3 + ch * sizeof(float);
                const char *  proj_seq = projected_bytes + seq * proj_nb2;
                const char *  gate_seq = gate_bytes + seq * gate_nb2 + ch * sizeof(float);
                const float * dt_seq   = dt_buf_opt ? (dt_buf_opt + seq * tokens * channels + ch) : nullptr;
                float * out_seq = output + seq * tokens * channels + ch;
                float * st_dst  = final_state + (seq * channels + ch) * state_size;

                if constexpr (STATE_CAP > 0) {
                    float state[STATE_CAP];
                    float decay_log2[STATE_CAP];
                    if constexpr (STATE_CAP == 16) {
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            state[n] = init_ptr[n];
                            decay_log2[n] = a_ch[decay_stride == 1 ? 0 : n] * kMambaLog2e;
                        }
                    } else {
                        for (int64_t n = 0; n < state_size; ++n) {
                            state[n] = init_ptr[n];
                            decay_log2[n] = a_ch[decay_stride == 1 ? 0 : n] * kMambaLog2e;
                        }
                    }

                    for (int64_t t = 0; t < tokens; ++t) {
                        const float * p = reinterpret_cast<const float *>(proj_seq + t * proj_nb1);
                        float dt;
                        if (dt_seq != nullptr) {
                            dt = dt_seq[t * channels];
                        } else {
                            float delta = b_dt;
                            for (int64_t k = 0; k < rank; ++k) {
                                delta = sycl::fma(dw_ch[k], p[k], delta);
                            }
                            dt = mamba_fast_softplus(delta);
                        }
                        const float sample = *reinterpret_cast<const float *>(x_seq + t * x_nb2);
                        const float injection = sample * dt;

                        float sum = 0.0f;
                        if constexpr (STATE_CAP == 16) {
                            #pragma unroll
                            for (int n = 0; n < 16; ++n) {
                                state[n] = sycl::fma(state[n], sycl::native::exp2(dt * decay_log2[n]), p[rank + n] * injection);
                                sum = sycl::fma(state[n], p[rank + 16 + n], sum);
                            }
                        } else {
                            for (int64_t n = 0; n < state_size; ++n) {
                                state[n] = sycl::fma(state[n], sycl::native::exp2(dt * decay_log2[n]), p[rank + n] * injection);
                                sum = sycl::fma(state[n], p[rank + state_size + n], sum);
                            }
                        }

                        const float z = *reinterpret_cast<const float *>(gate_seq + t * gate_nb1);
                        out_seq[t * channels] = mamba_fast_silu(z) * (sum + sample * skip);
                    }

                    if constexpr (STATE_CAP == 16) {
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            st_dst[n] = state[n];
                        }
                    } else {
                        for (int64_t n = 0; n < state_size; ++n) {
                            st_dst[n] = state[n];
                        }
                    }
                } else {
                    for (int64_t n = 0; n < state_size; ++n) {
                        st_dst[n] = init_ptr[n];
                    }
                    for (int64_t t = 0; t < tokens; ++t) {
                        const float * p = reinterpret_cast<const float *>(proj_seq + t * proj_nb1);
                        float dt;
                        if (dt_seq != nullptr) {
                            dt = dt_seq[t * channels];
                        } else {
                            float delta = b_dt;
                            for (int64_t k = 0; k < rank; ++k) {
                                delta = sycl::fma(dw_ch[k], p[k], delta);
                            }
                            dt = mamba_fast_softplus(delta);
                        }
                        const float sample = *reinterpret_cast<const float *>(x_seq + t * x_nb2);
                        const float injection = sample * dt;

                        float sum = 0.0f;
                        for (int64_t n = 0; n < state_size; ++n) {
                            const float a_log2 = a_ch[decay_stride == 1 ? 0 : n] * kMambaLog2e;
                            const float s_new = sycl::fma(st_dst[n], sycl::native::exp2(dt * a_log2), p[rank + n] * injection);
                            st_dst[n] = s_new;
                            sum = sycl::fma(s_new, p[rank + state_size + n], sum);
                        }

                        const float z = *reinterpret_cast<const float *>(gate_seq + t * gate_nb1);
                        out_seq[t * channels] = mamba_fast_silu(z) * (sum + sample * skip);
                    }
                }
            }
        });
}
} // namespace

void ggml_sycl_ssm_scan_mamba1(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/9);
    const ggml_tensor * initial   = dst->src[0];
    const ggml_tensor * x         = dst->src[1];
    const ggml_tensor * projected = dst->src[2];
    const ggml_tensor * A         = dst->src[3];
    const ggml_tensor * ids       = dst->src[4];
    const ggml_tensor * dt_w      = dst->src[5];
    const ggml_tensor * dt_bias   = dst->src[6];
    const ggml_tensor * D         = dst->src[7];
    const ggml_tensor * gate      = dst->src[8];

    GGML_ASSERT(initial->type   == GGML_TYPE_F32 && ggml_is_contiguous(initial));
    GGML_ASSERT(x->type         == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] == sizeof(float));
    GGML_ASSERT(projected->type == GGML_TYPE_F32 && projected->nb[0] == sizeof(float));
    GGML_ASSERT(A->type         == GGML_TYPE_F32 && ggml_is_contiguous(A));
    GGML_ASSERT(ids->type       == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(dt_w->type      == GGML_TYPE_F32 && ggml_is_contiguous(dt_w));
    GGML_ASSERT(dt_bias->type   == GGML_TYPE_F32 && ggml_is_contiguous(dt_bias));
    GGML_ASSERT(D->type         == GGML_TYPE_F32 && ggml_is_contiguous(D));
    GGML_ASSERT(gate->type      == GGML_TYPE_F32 && gate->nb[0] == sizeof(float));
    GGML_ASSERT(dst->type       == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t state_size   = initial->ne[0];
    const int64_t channels     = x->ne[1];
    const int64_t tokens       = x->ne[2];
    const int64_t sequences    = x->ne[3];
    const int64_t rank         = dt_w->ne[0];
    const int64_t decay_stride = A->ne[0];

    GGML_ASSERT(decay_stride == state_size || decay_stride == 1);
    GGML_ASSERT(channels * tokens * sequences + state_size * channels * sequences == ggml_nelements(dst));

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const char *    initial_bytes   = static_cast<const char *>(initial->data);
    const char *    x_bytes         = static_cast<const char *>(x->data);
    const char *    projected_bytes = static_cast<const char *>(projected->data);
    const float *   A_ptr           = static_cast<const float *>(A->data);
    const int32_t * ids_ptr         = static_cast<const int32_t *>(ids->data);
    const float *   dt_w_ptr        = static_cast<const float *>(dt_w->data);
    const float *   dt_bias_ptr     = static_cast<const float *>(dt_bias->data);
    const float *   D_ptr           = static_cast<const float *>(D->data);
    const char *    gate_bytes      = static_cast<const char *>(gate->data);

    float * output      = static_cast<float *>(dst->data);
    float * final_state = output + channels * tokens * sequences;

    const int64_t init_nb2  = static_cast<int64_t>(initial->nb[2]);
    const int64_t init_nb3  = static_cast<int64_t>(initial->nb[3]);
    const int64_t x_nb2     = static_cast<int64_t>(x->nb[2]);
    const int64_t x_nb3     = static_cast<int64_t>(x->nb[3]);
    const int64_t proj_nb1  = static_cast<int64_t>(projected->nb[1]);
    const int64_t proj_nb2  = static_cast<int64_t>(projected->nb[2]);
    const int64_t gate_nb1  = static_cast<int64_t>(gate->nb[1]);
    const int64_t gate_nb2  = static_cast<int64_t>(gate->nb[2]);

    const int64_t total_elems = sequences * tokens * channels;
    const bool use_dt_buf = tokens >= 8 && total_elems > 0;
    ggml_sycl_pool_alloc<float> dt_alloc(ctx.pool());
    const float * dt_ptr = nullptr;
    if (use_dt_buf) {
        dt_alloc.alloc(static_cast<size_t>(total_elems));
        if (rank <= 256) {
            launch_compute_dt_slm<8, 128>(
                *stream, projected_bytes, dt_w_ptr, dt_bias_ptr, dt_alloc.get(),
                channels, tokens, sequences, rank, proj_nb1, proj_nb2);
        } else {
            launch_compute_dt_direct(
                *stream, projected_bytes, dt_w_ptr, dt_bias_ptr, dt_alloc.get(),
                channels, tokens, sequences, rank, proj_nb1, proj_nb2);
        }
        dt_ptr = dt_alloc.get();
    }

    // Fast chunked parallel prefix scan for state_size == 16 when T >= 64
    if (state_size == 16 && tokens >= 64 && total_elems > 0) {
        int64_t chunk = 32;
        if (sequences * channels >= 1024 && tokens >= 2048) {
            chunk = 256;
        } else if (total_elems >= 512 * 1024) {
            chunk = 128;
        }
        const int64_t K = (tokens + chunk - 1) / chunk;
        const size_t scratch_elems = static_cast<size_t>(sequences * K * 16 * channels);
        ggml_sycl_pool_alloc<float> buf_a(ctx.pool());
        ggml_sycl_pool_alloc<float> buf_b(ctx.pool());
        ggml_sycl_pool_alloc<float> buf_s(ctx.pool());
        buf_a.alloc(scratch_elems);
        buf_b.alloc(scratch_elems);
        buf_s.alloc(scratch_elems);

        if (chunk == 256) {
            launch_mamba1_d16_chunked<256>(
                *stream, initial_bytes, x_bytes, projected_bytes, A_ptr, ids_ptr, D_ptr, gate_bytes,
                dt_ptr, buf_a.get(), buf_b.get(), buf_s.get(), output, final_state,
                channels, tokens, sequences, rank, decay_stride,
                init_nb2, init_nb3, x_nb2, x_nb3, proj_nb1, proj_nb2, gate_nb1, gate_nb2);
        } else if (chunk == 128) {
            launch_mamba1_d16_chunked<128>(
                *stream, initial_bytes, x_bytes, projected_bytes, A_ptr, ids_ptr, D_ptr, gate_bytes,
                dt_ptr, buf_a.get(), buf_b.get(), buf_s.get(), output, final_state,
                channels, tokens, sequences, rank, decay_stride,
                init_nb2, init_nb3, x_nb2, x_nb3, proj_nb1, proj_nb2, gate_nb1, gate_nb2);
        } else {
            launch_mamba1_d16_chunked<32>(
                *stream, initial_bytes, x_bytes, projected_bytes, A_ptr, ids_ptr, D_ptr, gate_bytes,
                dt_ptr, buf_a.get(), buf_b.get(), buf_s.get(), output, final_state,
                channels, tokens, sequences, rank, decay_stride,
                init_nb2, init_nb3, x_nb2, x_nb3, proj_nb1, proj_nb2, gate_nb1, gate_nb2);
        }
        return;
    }

    auto launch_seq = [&](auto cap_tag) {
        constexpr int CAP = decltype(cap_tag)::value;
        kernel_ssm_scan_mamba1_seq<CAP>(
            *stream, initial_bytes, x_bytes, projected_bytes, A_ptr, ids_ptr,
            dt_w_ptr, dt_bias_ptr, D_ptr, gate_bytes, dt_ptr,
            output, final_state,
            state_size, channels, tokens, sequences, rank, decay_stride,
            init_nb2, init_nb3, x_nb2, x_nb3, proj_nb1, proj_nb2, gate_nb1, gate_nb2);
    };

    if (state_size == 16) {
        launch_seq(std::integral_constant<int, 16>{});
    } else if (state_size <= 64) {
        launch_seq(std::integral_constant<int, 64>{});
    } else {
        launch_seq(std::integral_constant<int, 0>{});
    }
}

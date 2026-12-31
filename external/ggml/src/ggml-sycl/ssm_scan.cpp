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

template <int STATE_CAP>
static void kernel_ssm_scan_mamba1(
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
                const int64_t ch  = idx % channels;
                const int64_t seq = idx / channels;

                const int64_t slot = static_cast<int64_t>(ids[seq]);
                const float * init_ptr = reinterpret_cast<const float *>(
                    initial_bytes + slot * init_nb3 + ch * init_nb2);
                const float * dw_ch = dt_w + ch * rank;
                const float * a_ch  = A + ch * decay_stride;
                const float   b_dt  = dt_bias[ch];
                const float   skip  = D[ch];

                const char * x_seq    = x_bytes + seq * x_nb3 + ch * sizeof(float);
                const char * proj_seq = projected_bytes + seq * proj_nb2;
                const char * gate_seq = gate_bytes + seq * gate_nb2 + ch * sizeof(float);
                float * out_seq = output + seq * tokens * channels + ch;
                float * st_dst  = final_state + (seq * channels + ch) * state_size;

                if constexpr (STATE_CAP > 0) {
                    float state[STATE_CAP];
                    float decay[STATE_CAP];
                    if constexpr (STATE_CAP == 16) {
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            state[n] = init_ptr[n];
                            decay[n] = a_ch[decay_stride == 1 ? 0 : n];
                        }
                    } else {
                        for (int64_t n = 0; n < state_size; ++n) {
                            state[n] = init_ptr[n];
                            decay[n] = a_ch[decay_stride == 1 ? 0 : n];
                        }
                    }

                    for (int64_t t = 0; t < tokens; ++t) {
                        const float * p = reinterpret_cast<const float *>(proj_seq + t * proj_nb1);
                        float delta = b_dt;
                        for (int64_t k = 0; k < rank; ++k) {
                            delta = sycl::fma(dw_ch[k], p[k], delta);
                        }
                        const float dt = delta <= 20.0f ? sycl::log1p(sycl::exp(delta)) : delta;
                        const float sample = *reinterpret_cast<const float *>(x_seq + t * x_nb2);
                        const float injection = sample * dt;

                        float sum = 0.0f;
                        if constexpr (STATE_CAP == 16) {
                            #pragma unroll
                            for (int n = 0; n < 16; ++n) {
                                const float factor = sycl::exp(dt * decay[n]);
                                state[n] = sycl::fma(state[n], factor, p[rank + n] * injection);
                                sum = sycl::fma(state[n], p[rank + 16 + n], sum);
                            }
                        } else {
                            for (int64_t n = 0; n < state_size; ++n) {
                                const float factor = sycl::exp(dt * decay[n]);
                                state[n] = sycl::fma(state[n], factor, p[rank + n] * injection);
                                sum = sycl::fma(state[n], p[rank + state_size + n], sum);
                            }
                        }

                        const float z = *reinterpret_cast<const float *>(gate_seq + t * gate_nb1);
                        const float silu_z = z / (1.0f + sycl::exp(-z));
                        out_seq[t * channels] = silu_z * (sum + sample * skip);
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
                        float delta = b_dt;
                        for (int64_t k = 0; k < rank; ++k) {
                            delta = sycl::fma(dw_ch[k], p[k], delta);
                        }
                        const float dt = delta <= 20.0f ? sycl::log1p(sycl::exp(delta)) : delta;
                        const float sample = *reinterpret_cast<const float *>(x_seq + t * x_nb2);
                        const float injection = sample * dt;

                        float sum = 0.0f;
                        for (int64_t n = 0; n < state_size; ++n) {
                            const float a_n = a_ch[decay_stride == 1 ? 0 : n];
                            const float factor = sycl::exp(dt * a_n);
                            const float s_new = sycl::fma(st_dst[n], factor, p[rank + n] * injection);
                            st_dst[n] = s_new;
                            sum = sycl::fma(s_new, p[rank + state_size + n], sum);
                        }

                        const float z = *reinterpret_cast<const float *>(gate_seq + t * gate_nb1);
                        const float silu_z = z / (1.0f + sycl::exp(-z));
                        out_seq[t * channels] = silu_z * (sum + sample * skip);
                    }
                }
            }
        });
}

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

    float * output      = static_cast<float *>(dst->data);
    float * final_state = output + channels * tokens * sequences;

    auto launch = [&](auto cap_tag) {
        constexpr int CAP = decltype(cap_tag)::value;
        kernel_ssm_scan_mamba1<CAP>(
            *stream,
            static_cast<const char *>(initial->data),
            static_cast<const char *>(x->data),
            static_cast<const char *>(projected->data),
            static_cast<const float *>(A->data),
            static_cast<const int32_t *>(ids->data),
            static_cast<const float *>(dt_w->data),
            static_cast<const float *>(dt_bias->data),
            static_cast<const float *>(D->data),
            static_cast<const char *>(gate->data),
            output,
            final_state,
            state_size, channels, tokens, sequences, rank, decay_stride,
            static_cast<int64_t>(initial->nb[2]), static_cast<int64_t>(initial->nb[3]),
            static_cast<int64_t>(x->nb[2]), static_cast<int64_t>(x->nb[3]),
            static_cast<int64_t>(projected->nb[1]), static_cast<int64_t>(projected->nb[2]),
            static_cast<int64_t>(gate->nb[1]), static_cast<int64_t>(gate->nb[2]));
    };

    if (state_size == 16) {
        launch(std::integral_constant<int, 16>{});
    } else if (state_size <= 64) {
        launch(std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 0>{});
    }
}

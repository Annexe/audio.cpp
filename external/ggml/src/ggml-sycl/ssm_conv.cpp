#include "ssm_conv.hpp"
#include "common.hpp"

#include <cstdio>

using namespace sycl;

static void kernel_ssm_conv(
    queue &q,
    const float *src_data,
    const float *weights,
    float *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int n_s,
    int ncs __attribute__((unused)),
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq
) {
    const size_t total_work = static_cast<size_t>(d_inner) * static_cast<size_t>(n_t) * static_cast<size_t>(n_s);
    const size_t work_group_size = 256;
    const size_t num_work_groups = (total_work + work_group_size - 1) / work_group_size;

    const range<1> global_range(num_work_groups * work_group_size);
    const range<1> local_range(work_group_size);

    q.submit([&](handler &h) {
        h.parallel_for(
            nd_range<1>(global_range, local_range),
            [=](nd_item<1> item) {
                const size_t idx = item.get_global_id(0);
                if (idx >= total_work) {
                    return;
                }

                const int channel = static_cast<int>(idx % d_inner);
                const int token   = static_cast<int>((idx / d_inner) % n_t);
                const int seq     = static_cast<int>(idx / (static_cast<size_t>(d_inner) * static_cast<size_t>(n_t)));

                const float *s = src_data
                    + static_cast<size_t>(seq) * static_cast<size_t>(src_stride_seq)
                    + static_cast<size_t>(channel) * static_cast<size_t>(src_stride_inner)
                    + static_cast<size_t>(token);

                const float *c = weights + static_cast<size_t>(channel) * static_cast<size_t>(d_conv);

                float sumf = 0.0f;
                for (int i0 = 0; i0 < d_conv; ++i0) {
                    sumf += s[i0] * c[i0];
                }

                const size_t dst_idx =
                    static_cast<size_t>(seq) * static_cast<size_t>(dst_stride_seq) +
                    static_cast<size_t>(token) * static_cast<size_t>(dst_stride_token) +
                    static_cast<size_t>(channel);

                dst_data[dst_idx] = sumf;
            }
        );
    });
}

inline void ggml_sycl_op_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int d_conv   = src1->ne[0];
    const int ncs      = src0->ne[0];
    const int d_inner  = src0->ne[1];
    const int n_t      = dst->ne[1];
    const int n_s      = dst->ne[2];

    GGML_ASSERT(src0->ne[0] == d_conv - 1 + n_t);
    GGML_ASSERT(src0->ne[1] == d_inner);
    GGML_ASSERT(src1->ne[1] == d_inner);

    GGML_ASSERT(dst->ne[0] == d_inner);
    GGML_ASSERT(dst->ne[1] == n_t);
    GGML_ASSERT(dst->ne[2] == n_s);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const int src_stride_inner = ncs;
    const int src_stride_seq   = ncs * d_inner;
    const int dst_stride_token = d_inner;
    const int dst_stride_seq   = d_inner * n_t;

    try {
        queue *q = ctx.stream();

        const float *src_data = static_cast<const float *>(src0->data);
        const float *weights  = static_cast<const float *>(src1->data);
        float *dst_data       = static_cast<float *>(dst->data);

        GGML_ASSERT(src_data && weights && dst_data);

        kernel_ssm_conv(
            *q,
            src_data,
            weights,
            dst_data,
            d_conv,
            d_inner,
            n_t,
            n_s,
            ncs,
            src_stride_inner,
            src_stride_seq,
            dst_stride_token,
            dst_stride_seq
        );

    } catch (const std::exception &e) {
        std::fprintf(stderr, "[SYCL-SSM_CONV] ERROR: %s\n", e.what());
        throw;
    }
}

void ggml_sycl_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_ssm_conv(ctx, dst);
}

template <int FIXED_TAPS>
static void kernel_ssm_conv_causal_silu(
    sycl::queue & q,
    const char * x_bytes,
    const float * weights,
    const float * bias,
    float * dst_data,
    int64_t taps_arg,
    int64_t channels,
    int64_t tokens,
    int64_t sequences,
    int64_t x_nb0,
    int64_t x_nb1,
    int64_t x_nb2
) {
    const int64_t total_work = channels * tokens * sequences;
    if (total_work <= 0) {
        return;
    }
    constexpr int64_t work_group_size = 256;
    const int64_t needed_groups = (total_work + work_group_size - 1) / work_group_size;
    const int64_t num_work_groups = needed_groups < 65535 ? needed_groups : 65535;
    const int64_t grid_stride = num_work_groups * work_group_size;
    const int64_t taps = FIXED_TAPS > 0 ? FIXED_TAPS : taps_arg;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid_stride)),
                          sycl::range<1>(static_cast<size_t>(work_group_size))),
        [=](sycl::nd_item<1> item) {
            for (int64_t idx = static_cast<int64_t>(item.get_global_id(0));
                 idx < total_work;
                 idx += grid_stride) {
                const int64_t ch  = idx % channels;
                const int64_t tmp = idx / channels;
                const int64_t t   = tmp % tokens;
                const int64_t seq = tmp / tokens;

                const char * x_col = x_bytes + seq * x_nb2 + ch * x_nb1;
                const float * w_ch = weights + ch * taps;

                float sum = 0.0f;
                if constexpr (FIXED_TAPS == 4) {
                    if (t >= 3) {
                        const int64_t base_t = t - 3;
                        sum = sycl::fma(*reinterpret_cast<const float *>(x_col + (base_t + 0) * x_nb0), w_ch[0], sum);
                        sum = sycl::fma(*reinterpret_cast<const float *>(x_col + (base_t + 1) * x_nb0), w_ch[1], sum);
                        sum = sycl::fma(*reinterpret_cast<const float *>(x_col + (base_t + 2) * x_nb0), w_ch[2], sum);
                        sum = sycl::fma(*reinterpret_cast<const float *>(x_col + (base_t + 3) * x_nb0), w_ch[3], sum);
                    } else {
                        const int64_t k_start = 3 - t;
                        for (int64_t k = k_start; k < 4; ++k) {
                            const float s = *reinterpret_cast<const float *>(x_col + (t + k - 3) * x_nb0);
                            sum = sycl::fma(s, w_ch[k], sum);
                        }
                    }
                } else {
                    const int64_t k_start = (taps - 1 - t) > 0 ? (taps - 1 - t) : 0;
                    for (int64_t k = k_start; k < taps; ++k) {
                        const float s = *reinterpret_cast<const float *>(x_col + (t + k - taps + 1) * x_nb0);
                        sum = sycl::fma(s, w_ch[k], sum);
                    }
                }

                constexpr float kLog2e = 1.4426950408889634f;
                const float val = sum + bias[ch];
                dst_data[idx] = val * sycl::native::recip(1.0f + sycl::native::exp2(-val * kLog2e));
            }
        });
}

void ggml_sycl_ssm_conv_causal_silu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * w    = dst->src[1];
    const ggml_tensor * bias = dst->src[2];

    GGML_ASSERT(x->type    == GGML_TYPE_F32);
    GGML_ASSERT(w->type    == GGML_TYPE_F32);
    GGML_ASSERT(bias->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(bias));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t taps      = w->ne[0];
    const int64_t tokens    = x->ne[0];
    const int64_t channels  = x->ne[1];
    const int64_t sequences = x->ne[2];

    GGML_ASSERT(w->ne[1]    == channels);
    GGML_ASSERT(bias->ne[0] == channels);
    GGML_ASSERT(dst->ne[0]  == channels);
    GGML_ASSERT(dst->ne[1]  == tokens);
    GGML_ASSERT(dst->ne[2]  == sequences);

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const char *  x_bytes  = static_cast<const char *>(x->data);
    const float * weights  = static_cast<const float *>(w->data);
    const float * bias_ptr = static_cast<const float *>(bias->data);
    float *       dst_data = static_cast<float *>(dst->data);

    if (taps == 4) {
        kernel_ssm_conv_causal_silu<4>(
            *stream, x_bytes, weights, bias_ptr, dst_data,
            taps, channels, tokens, sequences,
            static_cast<int64_t>(x->nb[0]), static_cast<int64_t>(x->nb[1]), static_cast<int64_t>(x->nb[2]));
    } else {
        kernel_ssm_conv_causal_silu<0>(
            *stream, x_bytes, weights, bias_ptr, dst_data,
            taps, channels, tokens, sequences,
            static_cast<int64_t>(x->nb[0]), static_cast<int64_t>(x->nb[1]), static_cast<int64_t>(x->nb[2]));
    }
}

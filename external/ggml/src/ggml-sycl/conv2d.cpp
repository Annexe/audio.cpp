#include "conv2d.hpp"
#include "convert.hpp"
#if GGML_SYCL_DNNL
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <mutex>
#include <unordered_map>
#endif

struct conv2d_params {
    const int64_t IW, IH;
    const int64_t OW, OH;
    const int64_t KW, KH;
    const int64_t ST_X, ST_Y;
    const int64_t PD_X, PD_Y;
    const int64_t DL_X, DL_Y;
    const int64_t IC, OC, B;
    const int64_t total;
    const sycl::uint3 OW_fd, OH_fd, OC_fd;
};

template <typename T>
static void conv2d_direct_kernel(
    const float * X_D, const T * K_D, float * Y_D,
    const conv2d_params P,
    const int64_t x_s0, const int64_t x_s1, const int64_t x_s2, const int64_t x_s3,
    const int64_t k_s0, const int64_t k_s1, const int64_t k_s2, const int64_t k_s3,
    const int64_t y_s0, const int64_t y_s1, const int64_t y_s2, const int64_t y_s3,
    const sycl::id<1> id) {
    const int64_t idx = (int64_t)id[0];
    if (idx >= P.total) return;

    const uint32_t t1 = fastdiv((uint32_t) idx, P.OW_fd);
    const uint32_t t2 = fastdiv(t1, P.OH_fd);
    const int64_t  b  = fastdiv(t2, P.OC_fd);
    const int64_t  ow = idx - (int64_t) t1 * P.OW;
    const int64_t  oh = (int64_t) t1 - (int64_t) t2 * P.OH;
    const int64_t  oc = (int64_t) t2 - b * P.OC;

    float acc = 0.0f;
    for (int64_t ic = 0; ic < P.IC; ++ic) {
        for (int64_t kh = 0; kh < P.KH; ++kh) {
            const int64_t ih = oh * P.ST_Y + kh * P.DL_Y - P.PD_Y;
            if (ih < 0 || ih >= P.IH) continue;
            for (int64_t kw = 0; kw < P.KW; ++kw) {
                const int64_t iw = ow * P.ST_X + kw * P.DL_X - P.PD_X;
                if (iw < 0 || iw >= P.IW) continue;
                const float x_val = X_D[iw * x_s0 + ih * x_s1 + ic * x_s2 + b * x_s3];
                const float k_val = (float)K_D[kw * k_s0 + kh * k_s1 + ic * k_s2 + oc * k_s3];
                acc += x_val * k_val;
            }
        }
    }
    Y_D[ow * y_s0 + oh * y_s1 + oc * y_s2 + b * y_s3] = acc;
}

#if GGML_SYCL_DNNL
namespace {
struct Conv2dDnnlKey {
    int dev;
    int64_t B, IC, IH, IW, OC, OH, OW, KH, KW;
    int ST_X, ST_Y, PD_X, PD_Y, DL_X, DL_Y;
    bool cwhn_x, cwhn_w, f16;
    bool operator==(const Conv2dDnnlKey & o) const {
        return dev == o.dev && B == o.B && IC == o.IC && IH == o.IH && IW == o.IW &&
               OC == o.OC && OH == o.OH && OW == o.OW && KH == o.KH && KW == o.KW &&
               ST_X == o.ST_X && ST_Y == o.ST_Y && PD_X == o.PD_X && PD_Y == o.PD_Y &&
               DL_X == o.DL_X && DL_Y == o.DL_Y &&
               cwhn_x == o.cwhn_x && cwhn_w == o.cwhn_w && f16 == o.f16;
    }
};
struct Conv2dDnnlHash {
    size_t operator()(const Conv2dDnnlKey & k) const {
        size_t h = std::hash<int>{}(k.dev);
        auto mix = [&](int64_t v) { h ^= std::hash<int64_t>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        mix(k.B); mix(k.IC); mix(k.IH); mix(k.IW); mix(k.OC); mix(k.OH); mix(k.OW);
        mix(k.KH); mix(k.KW); mix(k.ST_X); mix(k.ST_Y); mix(k.PD_X); mix(k.PD_Y);
        mix(k.DL_X); mix(k.DL_Y);
        mix((int64_t)k.cwhn_x); mix((int64_t)k.cwhn_w); mix((int64_t)k.f16);
        return h;
    }
};
struct Conv2dDnnlEntry {
    dnnl::convolution_forward::primitive_desc pd;
    dnnl::convolution_forward prim;
    size_t scratchpad_bytes = 0;
};
} // namespace

static bool conv2d_try_onednn(ggml_backend_sycl_context & ctx, const conv2d_params & P,
                              const float * X_D, const void * K_D, float * Y_D,
                              bool cwhn_x, bool cwhn_w, bool use_f16, const queue_ptr & stream) {
    if (P.DL_X < 1 || P.DL_Y < 1) return false;
    const int64_t pad_r_x = (P.OW - 1) * P.ST_X + (P.KW - 1) * P.DL_X + 1 - P.IW - P.PD_X;
    const int64_t pad_r_y = (P.OH - 1) * P.ST_Y + (P.KH - 1) * P.DL_Y + 1 - P.IH - P.PD_Y;
    if (pad_r_x < 0 || pad_r_y < 0) return false;
    try {
        auto eng = ctx.engine_dnnl(stream);
        auto strm = ctx.stream_dnnl(stream);
        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        const dt src_dt = use_f16 ? dt::f16 : dt::f32;
        const dt wei_dt = use_f16 ? dt::f16 : dt::f32;
        const dt dst_dt = dt::f32;

        static std::mutex cache_mtx;
        static std::unordered_map<Conv2dDnnlKey, Conv2dDnnlEntry, Conv2dDnnlHash> cache;
        Conv2dDnnlKey key{ctx.device, P.B, P.IC, P.IH, P.IW, P.OC, P.OH, P.OW, P.KH, P.KW,
                          (int)P.ST_X, (int)P.ST_Y, (int)P.PD_X, (int)P.PD_Y, (int)P.DL_X, (int)P.DL_Y,
                          cwhn_x, cwhn_w, use_f16};

        dnnl::memory::desc src_md({P.B, P.IC, P.IH, P.IW}, src_dt, cwhn_x ? tag::nhwc : tag::nchw);
        dnnl::memory::desc wei_md({P.OC, P.IC, P.KH, P.KW}, wei_dt, cwhn_w ? tag::hwio : tag::oihw);
        dnnl::memory::desc dst_md({P.B, P.OC, P.OH, P.OW}, dst_dt, tag::nchw);

        const Conv2dDnnlEntry * entry_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                entry_ptr = &it->second;
            }
        }
        if (!entry_ptr) {
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
#ifdef GGML_SYCL_F16
            attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif
            auto pd = dnnl::convolution_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                src_md, wei_md, dst_md,
                {P.ST_Y, P.ST_X}, {P.DL_Y - 1, P.DL_X - 1}, {P.PD_Y, P.PD_X}, {pad_r_y, pad_r_x}, attr);
            Conv2dDnnlEntry e{pd, dnnl::convolution_forward(pd), pd.scratchpad_desc().get_size()};
            std::lock_guard<std::mutex> lock(cache_mtx);
            if (cache.size() >= 512) cache.clear();
            auto [ins_it, _] = cache.emplace(key, std::move(e));
            entry_ptr = &ins_it->second;
        }

        const void * src_ptr = X_D;
        ggml_sycl_pool_alloc<sycl::half> src_f16_alloc(ctx.pool());
        if (use_f16) {
            const int64_t n_src = P.B * P.IC * P.IH * P.IW;
            sycl::half * dst_h = src_f16_alloc.alloc((size_t)n_src);
            const int64_t bs = 256;
            const int64_t nw = ((n_src + bs - 1) / bs) * bs;
            stream->parallel_for(sycl::range<1>((size_t)nw), [=](sycl::id<1> id) {
                const int64_t i = (int64_t)id[0];
                if (i < n_src) dst_h[i] = (sycl::half)X_D[i];
            });
            src_ptr = dst_h;
        }

        auto src_mem = dnnl::memory(src_md, eng, const_cast<void *>(src_ptr));
        auto wei_mem = dnnl::memory(wei_md, eng, const_cast<void *>(K_D));
        auto dst_mem = dnnl::memory(dst_md, eng, Y_D);

        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * sp_ptr = entry_ptr->scratchpad_bytes > 0 ? scratchpad.alloc(entry_ptr->scratchpad_bytes) : nullptr;
        auto sp_mem = dnnl::memory(entry_ptr->pd.scratchpad_desc(), eng, sp_ptr);

        entry_ptr->prim.execute(strm, {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, dst_mem},
            {DNNL_ARG_SCRATCHPAD, sp_mem},
        });
        return true;
    } catch (...) {
        return false;
    }
}
#endif

void ggml_sycl_op_conv2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr stream = ctx.stream();

    const float * X_D = (const float *)input->data;
    const void *  K_D = kernel->data;
    float *       Y_D = (float *)dst->data;

    const int64_t IW = input->ne[0], IH = input->ne[1], IC = input->ne[2], B = input->ne[3];
    const int64_t KW = kernel->ne[0], KH = kernel->ne[1], OC = kernel->ne[3];
    const int64_t OW = dst->ne[0], OH = dst->ne[1];

    const int32_t * opts = (const int32_t *)dst->op_params;
    const int64_t ST_X = opts[0], ST_Y = opts[1];
    const int64_t PD_X = opts[2], PD_Y = opts[3];
    const int64_t DL_X = opts[4], DL_Y = opts[5];

    const int64_t total = B * OC * OH * OW;
    const conv2d_params params = { IW, IH, OW, OH, KW, KH, ST_X, ST_Y, PD_X, PD_Y, DL_X, DL_Y, IC, OC, B, total,
                                   init_fastdiv_values((uint32_t) OW), init_fastdiv_values((uint32_t) OH), init_fastdiv_values((uint32_t) OC) };
    const bool cwhn_x = ggml_is_contiguous_channels(input) && !ggml_is_contiguous(input);
    const bool cwhn_w = ggml_is_contiguous_channels(kernel) && !ggml_is_contiguous(kernel);

#if GGML_SYCL_DNNL
    if (!g_ggml_sycl_disable_dnn) {
#ifdef GGML_SYCL_F16
        const bool use_f16 = (kernel->type == GGML_TYPE_F16);
#else
        const bool use_f16 = false;
#endif
        if (kernel->type == GGML_TYPE_F32 || use_f16) {
            if (conv2d_try_onednn(ctx, params, X_D, K_D, Y_D, cwhn_x, cwhn_w, use_f16, stream)) {
                return;
            }
        }
    }
#endif

    const size_t x_ts = sizeof(float);
    const size_t k_ts = ggml_type_size(kernel->type);
    const size_t y_ts = sizeof(float);
    const int64_t x_s0 = input->nb[0] / x_ts, x_s1 = input->nb[1] / x_ts, x_s2 = input->nb[2] / x_ts, x_s3 = input->nb[3] / x_ts;
    const int64_t k_s0 = kernel->nb[0] / k_ts, k_s1 = kernel->nb[1] / k_ts, k_s2 = kernel->nb[2] / k_ts, k_s3 = kernel->nb[3] / k_ts;
    const int64_t y_s0 = dst->nb[0] / y_ts, y_s1 = dst->nb[1] / y_ts, y_s2 = dst->nb[2] / y_ts, y_s3 = dst->nb[3] / y_ts;

    if (kernel->type == GGML_TYPE_F16) {
        const sycl::half * K_h = (const sycl::half *)K_D;
        stream->parallel_for(sycl::range<1>((size_t)total), [=](sycl::id<1> id) {
            conv2d_direct_kernel<sycl::half>(X_D, K_h, Y_D, params, x_s0, x_s1, x_s2, x_s3, k_s0, k_s1, k_s2, k_s3, y_s0, y_s1, y_s2, y_s3, id);
        });
    } else {
        const float * K_f = (const float *)K_D;
        stream->parallel_for(sycl::range<1>((size_t)total), [=](sycl::id<1> id) {
            conv2d_direct_kernel<float>(X_D, K_f, Y_D, params, x_s0, x_s1, x_s2, x_s3, k_s0, k_s1, k_s2, k_s3, y_s0, y_s1, y_s2, y_s3, id);
        });
    }
}

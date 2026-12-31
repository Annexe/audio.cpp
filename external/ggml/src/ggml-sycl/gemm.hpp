//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <mutex>
#include <unordered_map>

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        dnnl::memory::dims a_dims = {batches_a, m, k };
        dnnl::memory::dims a_strides = {stra2, stra1, stra0};
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims = {batches_b, k, n };
        dnnl::memory::dims b_strides = {strb2, strb0, strb1};
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        struct DnnlMatmulKey {
            int dev, m, n, k, at, bt, ct;
            dnnl_dim_t stra0, stra1, stra2, strb0, strb1, strb2, batches_a, batches_b;
            bool operator==(const DnnlMatmulKey & o) const {
                return dev == o.dev && m == o.m && n == o.n && k == o.k &&
                       at == o.at && bt == o.bt && ct == o.ct &&
                       stra0 == o.stra0 && stra1 == o.stra1 && stra2 == o.stra2 &&
                       strb0 == o.strb0 && strb1 == o.strb1 && strb2 == o.strb2 &&
                       batches_a == o.batches_a && batches_b == o.batches_b;
            }
        };
        struct DnnlMatmulHash {
            size_t operator()(const DnnlMatmulKey & key) const {
                size_t h = std::hash<int>{}(key.dev);
                auto mix = [&](int64_t v) { h ^= std::hash<int64_t>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
                mix(key.m); mix(key.n); mix(key.k);
                mix(key.at); mix(key.bt); mix(key.ct);
                mix(key.stra0); mix(key.stra1); mix(key.stra2);
                mix(key.strb0); mix(key.strb1); mix(key.strb2);
                mix(key.batches_a); mix(key.batches_b);
                return h;
            }
        };
        struct DnnlMatmulEntry {
            dnnl::matmul::primitive_desc pd;
            dnnl::matmul prim;
        };

        using CacheMap = std::unordered_map<DnnlMatmulKey, DnnlMatmulEntry, DnnlMatmulHash>;
        struct PerCtxCache {
            std::mutex mtx;
            CacheMap map;
        };
        if (!ctx.dnnl_matmul_cache) {
            ctx.dnnl_matmul_cache = std::make_shared<PerCtxCache>();
        }
        auto & cache_obj = *static_cast<PerCtxCache *>(ctx.dnnl_matmul_cache.get());
        auto & cache_mtx = cache_obj.mtx;
        auto & cache = cache_obj.map;
        const DnnlMatmulKey key{
            ctx.device, m, n, k,
            static_cast<int>(at), static_cast<int>(bt), static_cast<int>(ct),
            stra0, stra1, stra2, strb0, strb1, strb2, batches_a, batches_b
        };

        const DnnlMatmulEntry * entry_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                entry_ptr = &it->second;
            }
        }
        if (!entry_ptr) {
            dnnl::memory::dims c_dims = { std::max(batches_a, batches_b), m, n};
            dnnl::memory::dims c_strides = {(dnnl_dim_t)m*n, 1, m};
            const auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);
            dnnl::primitive_attr primitive_attr;
            primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
#ifdef GGML_SYCL_F16
            primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif
            auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
            DnnlMatmulEntry e{matmul_pd, dnnl::matmul(matmul_pd)};
            std::lock_guard<std::mutex> lock(cache_mtx);
            if (cache.size() >= 512) {
                cache.clear();
            }
            auto [ins_it, _] = cache.emplace(key, std::move(e));
            entry_ptr = &ins_it->second;
        }

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto c_mem = dnnl::memory(entry_ptr->pd.dst_desc(), eng, c);

        auto scratchpad_md = entry_ptr->pd.scratchpad_desc();
        auto scratchpad_mem = ctx.get_scratchpad_mem(scratchpad_md, eng, q);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });
        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        entry_ptr->prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, (dnnl_dim_t)k * m, b, bt, 1, k, (dnnl_dim_t)n * k, c, ct, q, 1, 1);
    }

    static bool supports_s8_gs256(ggml_backend_sycl_context & ctx, const queue_ptr & q) {
        static int s_cap[GGML_SYCL_MAX_DEVICES];
        static bool s_init = false;
        if (!s_init) {
            for (int i = 0; i < GGML_SYCL_MAX_DEVICES; ++i) {
                s_cap[i] = -1;
            }
            s_init = true;
        }
        const int dev = ctx.device;
        if (dev < 0 || dev >= GGML_SYCL_MAX_DEVICES) {
            return false;
        }
        if (s_cap[dev] >= 0) {
            return s_cap[dev] == 1;
        }
        try {
            auto eng = ctx.engine_dnnl(q);
            auto src_md = dnnl::memory::desc({ 32, 256 }, dt::s8, tag::ab);
            auto wei_md = dnnl::memory::desc({ 256, 32 }, dt::s8, { 1, 256 });
            auto dst_md = dnnl::memory::desc({ 32, 32 }, dt::f32, tag::ab);
            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { 256, 1 }, dt::f32);
            attr.set_scales(DNNL_ARG_SRC,     (1 << 0) | (1 << 1), { 1, 256 }, dt::f32);
            auto pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
            (void) pd;
            s_cap[dev] = 1;
        } catch (const dnnl::error &) {
            s_cap[dev] = 0;
        }
        return s_cap[dev] == 1;
    }

    static void row_gemm_s8_gs256(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const int8_t * wei_s8, const float * wei_sc_ab,
        const int8_t * src_s8, const float * src_sc_ab,
        float * dst_f32, const queue_ptr & q) {
        auto stream = ctx.stream_dnnl(q);
        auto eng    = ctx.engine_dnnl(q);

        auto src_md    = dnnl::memory::desc({ n, k }, dt::s8, tag::ab);
        auto wei_md    = dnnl::memory::desc({ k, m }, dt::s8, { 1, k });
        auto dst_md    = dnnl::memory::desc({ n, m }, dt::f32, tag::ab);
        auto wei_sc_md = dnnl::memory::desc({ k / 256, m }, dt::f32, tag::ab);
        auto src_sc_md = dnnl::memory::desc({ n, k / 256 }, dt::f32, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { 256, 1 }, dt::f32);
        attr.set_scales(DNNL_ARG_SRC,     (1 << 0) | (1 << 1), { 1, 256 }, dt::f32);

        auto pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
        auto matmul_prim = dnnl::matmul(pd);

        auto src_mem    = dnnl::memory(src_md, eng, const_cast<int8_t *>(src_s8));
        auto wei_mem    = dnnl::memory(wei_md, eng, const_cast<int8_t *>(wei_s8));
        auto dst_mem    = dnnl::memory(pd.dst_desc(), eng, dst_f32);
        auto wei_sc_mem = dnnl::memory(wei_sc_md, eng, const_cast<float *>(wei_sc_ab));
        auto src_sc_mem = dnnl::memory(src_sc_md, eng, const_cast<float *>(src_sc_ab));

        const auto scratchpad_md = pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, src_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, wei_mem });
        matmul_args.insert({ DNNL_ARG_DST, dst_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });
        matmul_args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_sc_mem });
        matmul_args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_sc_mem });

        matmul_prim.execute(stream, matmul_args);
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP

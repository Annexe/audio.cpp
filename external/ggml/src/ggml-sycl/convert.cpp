#include "convert.hpp"
#include "dequantize.hpp"
#include "presets.hpp"

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k,
                             const sycl::nd_item<3> &item_ct1) {
    const int64_t i = 2 * (item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                       item_ct1.get_local_id(2));

    if (i >= k) {
        return;
    }

    const int64_t ib = i/qk; // block index
    const int64_t iqs = (i%qk)/qr; // quant index
    const int64_t iybs = i - i%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2 v;
    dequantize_kernel(vx, ib, iqs, v);

    y[iybs + iqs + 0] = v.x();
    y[iybs + iqs + y_offset] = v.y();
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_sycl(const void *__restrict__ vx,
                                  dst_t *__restrict__ y, const int64_t k,
                                  dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + 2*SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2*SYCL_DEQUANTIZE_BLOCK_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});
        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(1, 1, num_blocks) *
                    sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block<qk, qr, dequantize_kernel>(vx, y, k, item_ct1);
            });
    }
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#endif
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_0(vx, y, nb32, item_ct1);
                             });
    }
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    int constexpr WARP_K = WARP_SIZE * QK4_0;
    const int n_warp = (k + WARP_K - 1) / WARP_K;
    GGML_ASSERT(k % 2 == 0);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_warp) *
        sycl::range<3>(1, 1, WARP_SIZE),
        sycl::range<3>(1, 1, WARP_SIZE)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]]{
            dequantize_block_q4_0_reorder(vx, y, k, item_ct1);
        });

}

template <typename dst_t>
static void dequantize_row_q8_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    int constexpr WARP_K = WARP_SIZE * QK8_0;
    const int n_warp = (k + WARP_K - 1) / WARP_K;
    GGML_ASSERT(k % QK8_0 == 0);
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, n_warp) *
        sycl::range<3>(1, 1, WARP_SIZE),
        sycl::range<3>(1, 1, WARP_SIZE)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]]{
            dequantize_block_q8_0_reorder(vx, y, k, item_ct1);
        });

}

template <typename dst_t>
static void dequantize_row_q4_1_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_1(vx, y, nb32, item_ct1);
                             });
    }
}


template <typename dst_t>
static void dequantize_row_q4_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_K(vx, y, get_pointer(scale_local_acc), item_ct1);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_q4_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    const size_t  local_size  = 32;
    const size_t  global_size = nb * local_size;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                         [=](sycl::nd_item<1> item_ct1) {
                             dequantize_block_q4_K_reorder(vx, y, get_pointer(scale_local_acc), item_ct1, nb);
                         });
    });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q5_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q5_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(K_SCALE_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block_q5_K_reorder(vx, y, get_pointer(scale_local_acc), item_ct1, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) { dequantize_block_q6_K_reorder(vx, y, item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq1_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_s(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq1_m_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_m(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xxs(
                                     vx, y, item_ct1, iq2xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xs(
                                     vx, y, item_ct1, iq2xs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                      dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_s(vx, y, item_ct1);
                             });
        });
    }
}


template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_xxs(
                                     vx, y, item_ct1, iq3xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_s(
                                     vx, y, item_ct1, kmask_iq2xs, iq3s_grid);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
#if QK_K == 64
    dequantize_row_iq4_nl_sycl(vx, y, k, stream);
#else
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_xs(vx, y, item_ct1);
                      });
            });
      }
#endif
}

template <typename dst_t>
static void dequantize_row_iq4_nl_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_nl(vx, y, item_ct1);
                      });
            });
      }
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_mxfp4(vx, y, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_nvfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            dequantize_block_nvfp4(vx, y, k);
        });
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i00 = 2 * (int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2));

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

    const int64_t ib = ibx0 + i00/qk; // block index
    const int64_t iqs = (i00%qk)/qr; // quant index
    const int64_t iybs = i00 - i00%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    #ifdef GGML_SYCL_F16
        sycl::half2 v;
    #else
        sycl::float2 v;
    #endif

    dequantize_kernel(vx, ib, iqs, v);

    const int64_t iy0 = ((i03*ne02 + i02)*ne01 + i01)*ne00 + iybs + iqs;
    y[iy0 + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iy0 + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc_sycl(const void *    vx,
                                  dst_t *         y,
                                  const int64_t   ne00,
                                  const int64_t   ne01,
                                  const int64_t   ne02,
                                  const int64_t   ne03,
                                  const int64_t   s01,
                                  const int64_t   s02,
                                  const int64_t   s03,
                                  dpct::queue_ptr stream) {
    const dpct::dim3 num_blocks((ne00 + 2 * SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2 * SYCL_DEQUANTIZE_BLOCK_SIZE), ne01,
                                ne02 * ne03);
    stream->parallel_for(sycl::nd_range<3>(num_blocks * sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) {
                             GGML_UNUSED(item_ct1);
                             dequantize_block_nc<qk, qr, dequantize_kernel>(vx, y, ne00, ne01, ne02, s01, s02, s03);
                         });
}
template <typename src_t, typename dst_t>
static void convert_unary_nc(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
                          const sycl::nd_item<3> & item_ct1) {

    const int64_t work_group_size = item_ct1.get_local_range(2);
    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    // make each work-item deal with more elements since sycl global range can not exceed max int
    const src_t * x = static_cast<const src_t *>(vx);
    const int64_t ix = i03 * s03 + i02 * s02 + i01 * s01;
    const int64_t iy = ((i03 * ne02 + i02) * ne01 + i01) * ne00;

#pragma unroll
    for (int64_t i00 = global_id; i00 < ne00; i00 += work_group_size * item_ct1.get_group_range(2)) {
        y[iy + i00] = static_cast<dst_t>(x[ix + i00]);
    }
}

template <typename src_t, typename dst_t>
static void convert_unary_nc_sycl(const void * __restrict__ vx, dst_t * __restrict__ y,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                  const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(ne00, SYCL_DEQUANTIZE_BLOCK_SIZE));

    // decrease global range when it exceeds the max int
    // TODO: Downsample logic is separated from the kernel, a rewrite is desirable
    int64_t        downsized_workgroup = downsample_sycl_global_range(global_size[0], SYCL_DEQUANTIZE_BLOCK_SIZE);
    sycl::range<3> workgroup_size(1, 1, downsized_workgroup);

    queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size), [=](sycl::nd_item<3> item_ct1) {
        convert_unary_nc<src_t>(vx, y, ne00, ne01, ne02, s01, s02, s03, item_ct1);
    });
}

template <typename src_t, typename dst_t>
static void convert_unary_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr queue) {
    convert_unary_nc_sycl<src_t>(vx, y, k, 1, 1, 1, k, k, k, queue);
}


to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            if (dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q4_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK4_0, QR4_0, dequantize_q4_0>;
            }
        case GGML_TYPE_Q4_1:
            return dequantize_block_sycl<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK8_0, QR8_0, dequantize_q8_0>;
            }
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_sycl;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_sycl;
        case GGML_TYPE_Q4_K:
            if (dst->src[0]->extra && ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (dst->src[0]->extra && ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (dst->src[0]->extra && ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_sycl;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_sycl;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_sycl;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_sycl;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
            return nullptr;
    }
}

to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor *dst) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            if (dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q4_0_sycl_reorder;
            } else {
                return dequantize_row_q4_0_sycl;
            }
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_sycl;
        case GGML_TYPE_Q5_0:
            return dequantize_block_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK8_0, QR8_0, dequantize_q8_0>;
            }
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_sycl;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_sycl;
        case GGML_TYPE_Q4_K:
            if (dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (dst->src[0]->extra && ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (dst->src[0]->extra && ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_sycl;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_sycl;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_sycl;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_sycl;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
            return nullptr;
    }
}


#ifdef GGML_SYCL_HAS_BF16
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * /*dst*/) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
            return nullptr;
    }
}
#endif

to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_Q4_0:
            return dequantize_block_nc_sycl<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_nc_sycl<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_nc_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_nc_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_nc_sycl<QK8_0, QR8_0, dequantize_q8_0>;
        default:
            return nullptr;
    }
}


template <bool REORDERED>
static void dequantize_q4_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, dm) == 0 &&
                  offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;

            const uint8_t * scp;
            const uint8_t * qsp;
            sycl::half2 dm_v;
            if constexpr (REORDERED) {
                qsp  = base + ib * (QK_K / 2);
                scp  = base + nb * (QK_K / 2) + ib * K_SCALE_SIZE;
                dm_v = *reinterpret_cast<const sycl::half2 *>(base + nb * (QK_K / 2 + K_SCALE_SIZE) + ib * sizeof(sycl::half2));
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q4_K);
                dm_v = *reinterpret_cast<const sycl::half2 *>(blk);
                scp  = blk + 4;
                qsp  = blk + 16;
            }

            const uint8_t sv = g32 < 4 ? (scp[g32] & 63) : ((scp[g32 + 4] & 0xF) | ((scp[g32 - 4] >> 6) << 4));
            const uint8_t mv = g32 < 4 ? (scp[g32 + 4] & 63) : ((scp[g32 + 4] >> 4) | ((scp[g32] >> 6) << 4));
            const float d  = (float) dm_v.x() * (float) sv;
            const float mn = (float) dm_v.y() * (float) mv;

            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4 *>(qsp + (l >> 2) * 32 + (l & 1) * 16);
            const int sh = ((l >> 1) & 1) * 4;
            const uint32_t u[4] = { raw.x(), raw.y(), raw.z(), raw.w() };
            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v0 = d * (float) ((u[c] >> (0  + sh)) & 0xF) - mn;
                const float v1 = d * (float) ((u[c] >> (8  + sh)) & 0xF) - mn;
                const float v2 = d * (float) ((u[c] >> (16 + sh)) & 0xF) - mn;
                const float v3 = d * (float) ((u[c] >> (24 + sh)) & 0xF) - mn;
                vals[c * 4 + 0] = v0;
                vals[c * 4 + 1] = v1;
                vals[c * 4 + 2] = v2;
                vals[c * 4 + 3] = v3;
                amax = sycl::fmax(amax, sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                                   sycl::fmax(sycl::fabs(v2), sycl::fabs(v3))));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_q5_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, dm) == 0 &&
                  offsetof(block_q5_K, scales) == 4 && offsetof(block_q5_K, qh) == 16 &&
                  offsetof(block_q5_K, qs) == 48);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;

            const uint8_t * scp;
            const uint8_t * qhp;
            const uint8_t * qsp;
            sycl::half2 dm_v;
            if constexpr (REORDERED) {
                qsp  = base + ib * (QK_K / 2);
                qhp  = base + nb * (QK_K / 2) + ib * (QK_K / 8);
                scp  = base + nb * (QK_K / 2 + QK_K / 8) + ib * K_SCALE_SIZE;
                dm_v = *reinterpret_cast<const sycl::half2 *>(
                    base + nb * (QK_K / 2 + QK_K / 8 + K_SCALE_SIZE) + ib * sizeof(sycl::half2));
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q5_K);
                dm_v = *reinterpret_cast<const sycl::half2 *>(blk);
                scp  = blk + 4;
                qhp  = blk + 16;
                qsp  = blk + 48;
            }

            const uint8_t sv = g32 < 4 ? (scp[g32] & 63) : ((scp[g32 + 4] & 0xF) | ((scp[g32 - 4] >> 6) << 4));
            const uint8_t mv = g32 < 4 ? (scp[g32 + 4] & 63) : ((scp[g32 + 4] >> 4) | ((scp[g32] >> 6) << 4));
            const float d  = (float) dm_v.x() * (float) sv;
            const float mn = (float) dm_v.y() * (float) mv;

            const int off = (l & 1) * 16;
            const int sh  = ((l >> 1) & 1) * 4;
            const uint32_t hm = 1u << g32;
            const sycl::uint4 raw_s = *reinterpret_cast<const sycl::uint4 *>(qsp + (l >> 2) * 32 + off);
            const sycl::uint4 raw_h = *reinterpret_cast<const sycl::uint4 *>(qhp + off);
            const uint32_t us[4] = { raw_s.x(), raw_s.y(), raw_s.z(), raw_s.w() };
            const uint32_t uh[4] = { raw_h.x(), raw_h.y(), raw_h.z(), raw_h.w() };
            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t q4 = (us[c] >> (b * 8 + sh)) & 0xFu;
                    const uint32_t qh = ((uh[c] >> (b * 8)) & hm) ? 16u : 0u;
                    const float v = d * (float) (q4 + qh) - mn;
                    vals[c * 4 + b] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_q6_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, ql) == 0 &&
                  offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 &&
                  offsetof(block_q6_K, d) == 208);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int ip  = l >> 3;
            const int eh0 = (l & 7) * 16;

            const uint8_t * ql_base;
            const uint8_t * qh_base;
            const int8_t *  sc_base;
            float dv;
            if constexpr (REORDERED) {
                ql_base = base + ib * (QK_K / 2);
                qh_base = base + nb * (QK_K / 2) + ib * (QK_K / 4);
                sc_base = reinterpret_cast<const int8_t *>(base + nb * (QK_K / 2 + QK_K / 4) + ib * (QK_K / 16));
                dv      = (float) *reinterpret_cast<const sycl::half *>(
                    base + nb * (QK_K / 2 + QK_K / 4 + QK_K / 16) + ib * sizeof(sycl::half));
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q6_K);
                ql_base = blk;
                qh_base = blk + 128;
                sc_base = reinterpret_cast<const int8_t *>(blk + 192);
                dv      = (float) *reinterpret_cast<const sycl::half *>(blk + 208);
            }

            const float d_sc  = dv * (float) sc_base[l];
            const int   shift = (eh0 >= 64) ? 4 : 0;
            const int   qb    = 2 * (eh0 / 32);
            const uint8_t * ql_p = ql_base + 64 * ip + (eh0 & 63);
            const uint8_t * qh_p = qh_base + 32 * ip + (eh0 & 31);

            float vals[16];
            float amax = 0.0f;
            if constexpr (REORDERED) {
                const sycl::uint4 rl = *reinterpret_cast<const sycl::uint4 *>(ql_p);
                const sycl::uint4 rh = *reinterpret_cast<const sycl::uint4 *>(qh_p);
                const uint32_t ul[4] = { rl.x(), rl.y(), rl.z(), rl.w() };
                const uint32_t uh[4] = { rh.x(), rh.y(), rh.z(), rh.w() };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q6 = (int) (((ul[c] >> (b * 8 + shift)) & 0xFu) |
                                              (((uh[c] >> (b * 8 + qb)) & 3u) << 4)) - 32;
                        const float v = d_sc * (float) q6;
                        vals[c * 4 + b] = v;
                        amax = sycl::fmax(amax, sycl::fabs(v));
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int q6 = (int) (((ql_p[i] >> shift) & 0xFu) |
                                          (((qh_p[i] >> qb) & 3u) << 4)) - 32;
                    const float v = d_sc * (float) q6;
                    vals[i] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_iq4_xs_to_s8_gs256_impl(const void * __restrict__ src0,
                                               int8_t * __restrict__ dst_s8,
                                               float * __restrict__ dst_sc_ab,
                                               int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_iq4_xs) == 136 && offsetof(block_iq4_xs, d) == 0 &&
                  offsetof(block_iq4_xs, scales_h) == 2 && offsetof(block_iq4_xs, scales_l) == 4 &&
                  offsetof(block_iq4_xs, qs) == 8);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;
            const int sh  = (l & 1) * 4;

            const uint8_t * qsp;
            const uint8_t * meta;
            if constexpr (REORDERED) {
                qsp  = base + ib * (QK_K / 2);
                meta = base + nb * (QK_K / 2) + ib * offsetof(block_iq4_xs, qs);
            } else {
                const uint8_t * blk = base + ib * sizeof(block_iq4_xs);
                meta = blk;
                qsp  = blk + offsetof(block_iq4_xs, qs);
            }

            const float    dh       = (float) *reinterpret_cast<const sycl::half *>(meta);
            const uint16_t scales_h = *reinterpret_cast<const uint16_t *>(meta + 2);
            const uint8_t  scales_l = meta[4 + (g32 >> 1)];
            const int      ls       = (int) (((scales_l >> (4 * (g32 & 1))) & 0xFu) |
                                             (((scales_h >> (2 * g32)) & 3u) << 4)) - 32;
            const float    d_g      = dh * (float) ls;
            const uint8_t * qp      = qsp + g32 * 16;

            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = d_g * (float) kvalues_iq4nl[(qp[i] >> sh) & 0xFu];
                vals[i] = v;
                amax = sycl::fmax(amax, sycl::fabs(v));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_q8_0_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, d) == 0 && offsetof(block_q8_0, qs) == 2);
    const size_t bpr    = (size_t) (K / QK_K);
    const size_t nb     = (size_t) M * bpr;
    const size_t nb_q8  = nb * (QK_K / QK8_0);
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l       = (int) sg.get_local_id()[0];
            const size_t iq8  = ib * (QK_K / QK8_0) + (size_t) (l >> 1);
            const int off     = (l & 1) * 16;

            float d_v;
            const int8_t * qp;
            if constexpr (REORDERED) {
                qp  = reinterpret_cast<const int8_t *>(base + iq8 * QK8_0 + off);
                d_v = (float) reinterpret_cast<const sycl::half *>(base + nb_q8 * QK8_0)[iq8];
            } else {
                const uint8_t * blk = base + iq8 * sizeof(block_q8_0);
                d_v = (float) *reinterpret_cast<const sycl::half *>(blk);
                qp  = reinterpret_cast<const int8_t *>(blk + 2 + off);
            }

            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = d_v * (float) qp[i];
                vals[i] = v;
                amax = sycl::fmax(amax, sycl::fabs(v));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

bool ggml_sycl_w8a8_supports_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

void ggml_sycl_dequantize_to_s8_gs256(ggml_type type, const void * __restrict__ src0, bool reordered,
                                      int8_t * __restrict__ dst_s8, float * __restrict__ dst_sc_ab,
                                      int64_t M, int64_t K, dpct::queue_ptr stream) {
    GGML_ASSERT(K % QK_K == 0);
    switch (type) {
        case GGML_TYPE_Q4_K:
            if (reordered) dequantize_q4_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q4_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q5_K:
            if (reordered) dequantize_q5_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q5_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q6_K:
            if (reordered) dequantize_q6_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q6_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            if (reordered) dequantize_iq4_xs_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_iq4_xs_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q8_0:
            if (reordered) dequantize_q8_0_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q8_0_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        default:
            GGML_ABORT("ggml_sycl_dequantize_to_s8_gs256: unsupported type %s\n", ggml_type_name(type));
    }
}

template <bool ALIGNED>
static void quantize_f32_to_s8_gs256_impl(const float * __restrict__ src,
                                          int8_t * __restrict__ dst_s8,
                                          float * __restrict__ dst_sc_ab,
                                          int64_t N, int64_t K, dpct::queue_ptr stream) {
    const size_t bpr      = (size_t) (K / QK_K);
    const size_t total_sb = (size_t) N * bpr;
    if (total_sb == 0) {
        return;
    }
    const size_t wg_sgs = 8;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((total_sb + wg_sgs - 1) / wg_sgs) * wg;
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t sb_idx = it.get_global_id(0) >> 4;
            if (sb_idx >= total_sb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l      = (int) sg.get_local_id()[0];
            const size_t n   = sb_idx / bpr;
            const size_t sb  = sb_idx - n * bpr;
            const float * xp = src + n * (size_t) K + sb * QK_K + l * 16;
            float vals[16];
            float amax = 0.0f;
            if constexpr (ALIGNED) {
                const sycl::float4 * xp4 = reinterpret_cast<const sycl::float4 *>(xp);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const sycl::float4 v = xp4[c];
                    vals[c * 4 + 0] = v.x();
                    vals[c * 4 + 1] = v.y();
                    vals[c * 4 + 2] = v.z();
                    vals[c * 4 + 3] = v.w();
                    amax = sycl::fmax(amax, sycl::fmax(sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y())),
                                                       sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w()))));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float v = xp[i];
                    vals[i] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            *reinterpret_cast<sycl::int4 *>(dst_s8 + n * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[n * bpr + sb] = sc_out;
            }
        });
}

void ggml_sycl_quantize_f32_to_s8_gs256(const float * __restrict__ src,
                                        int8_t * __restrict__ dst_s8, float * __restrict__ dst_sc_ab,
                                        int64_t N, int64_t K, dpct::queue_ptr stream) {
    GGML_ASSERT(K % QK_K == 0);
    if ((((uintptr_t) src) & 15) == 0) {
        quantize_f32_to_s8_gs256_impl<true>(src, dst_s8, dst_sc_ab, N, K, stream);
    } else {
        quantize_f32_to_s8_gs256_impl<false>(src, dst_s8, dst_sc_ab, N, K, stream);
    }
}

// 独立硬件探针: 验证 RKNN 输入布局查询、外部 DMA-BUF FD 导入及 set_io_mem + outputs_get 混用
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/image_io.h"
#include "rknn_api.h"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace edgeflow;

namespace {

void check(int rc, const char* name) {
    if (rc != RKNN_SUCC) {
        throw std::runtime_error(std::string(name) + " rc=" + std::to_string(rc));
    }
}

void check(const Status& s) {
    if (!s.ok()) {
        throw std::runtime_error(s.message());
    }
}

struct Probe {
    DmaBuf dma;
    rknn_context ctx{};
    rknn_tensor_mem* mem = nullptr;

    ~Probe() {
        if (mem) {
            (void)rknn_destroy_mem(ctx, mem);
        }
        if (ctx) {
            (void)rknn_destroy(ctx);
        }
    }

    rknn_tensor_attr query(rknn_query_cmd cmd, unsigned index = 0) {
        rknn_tensor_attr a{};
        a.index = index;
        check(rknn_query(ctx, cmd, &a, sizeof(a)), "query attr");
        std::cout << "cmd=" << cmd << " index=" << index << " " << get_format_string(a.fmt) << " "
                  << get_type_string(a.type) << " dims=";
        for (unsigned i = 0; i < a.n_dims; ++i) {
            std::cout << (i ? "x" : "") << a.dims[i];
        }
        std::cout << " w_stride=" << a.w_stride << " h_stride=" << a.h_stride
                  << " bytes=" << a.size << " with_stride=" << a.size_with_stride << "\n";
        return a;
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) {
        return 2;
    }
    std::cout << std::unitbuf;
    Probe p;
    check(rknn_init(&p.ctx, argv[1], 0, 0, nullptr), "init");
    rknn_sdk_version ver{};
    check(rknn_query(p.ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)), "sdk");
    std::cout << argv[1] << " mode=" << argv[3]
              << " runtime=" << ver.api_version << " driver=" << ver.drv_version << "\n";

    auto a = p.query(RKNN_QUERY_INPUT_ATTR);
    p.query(RKNN_QUERY_NATIVE_INPUT_ATTR);
    auto nhwc = p.query(RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR);

    rknn_input_output_num count{};
    check(rknn_query(p.ctx, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "count");
    if (count.n_input != 1) {
        return 2;
    }

    std::vector<rknn_output> outputs(count.n_output);
    std::vector<std::vector<unsigned char>> bytes(count.n_output);
    for (unsigned i = 0; i < count.n_output; ++i) {
        auto attr = p.query(RKNN_QUERY_OUTPUT_ATTR, i);
        p.query(RKNN_QUERY_NATIVE_OUTPUT_ATTR, i);
        bytes[i].resize(attr.size);
        outputs[i].index = i;
        outputs[i].is_prealloc = 1;
        outputs[i].size = attr.size;
        outputs[i].buf = bytes[i].data();
    }

    RgbImage im;
    check(LoadJpegRgb24(argv[2], im));
    if (a.n_elems != im.data.size() || a.fmt != RKNN_TENSOR_NHWC) {
        return 2;
    }

    DmaBufAllocator heap;
    check(DmaBufAllocator::Open(heap));
    const bool mapped = std::string(argv[3]) == "mapped";
    check(heap.Allocate(std::max(nhwc.size_with_stride, a.n_elems), p.dma, true));
    check(p.dma.SyncStart(DmaBufSyncMode::Write));
    std::memcpy(p.dma.Data(), im.data.data(), im.data.size());
    check(p.dma.SyncEnd(DmaBufSyncMode::Write));

    p.mem = rknn_create_mem_from_fd(
        p.ctx, p.dma.Fd(), mapped ? p.dma.Data() : nullptr, static_cast<uint32_t>(p.dma.SizeBytes()), 0
    );
    if (!p.mem) {
        throw std::runtime_error("import rejected");
    }
    std::cout << "imported mapped_by_sdk=" << (p.mem->virt_addr != nullptr) << "\n";

    a.type = RKNN_TENSOR_UINT8;
    a.fmt = RKNN_TENSOR_NHWC;
    a.pass_through = 0;
    check(rknn_set_io_mem(p.ctx, p.mem, &a), "set_io_mem");
    check(rknn_run(p.ctx, nullptr), "run");
    check(rknn_outputs_get(p.ctx, count.n_output, outputs.data(), nullptr), "outputs_get");

    uint64_t hash = 14695981039346656037ULL;
    for (const auto& v : bytes) {
        for (auto x : v) {
            hash = (hash ^ x) * 1099511628211ULL;
        }
    }
    check(rknn_outputs_release(p.ctx, count.n_output, outputs.data()), "release");

    std::cout << "after set_io_mem and run\n";
    p.query(RKNN_QUERY_INPUT_ATTR);
    p.query(RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR);

    check(rknn_destroy_mem(p.ctx, p.mem), "destroy_mem");
    p.mem = nullptr;
    if (::fcntl(p.dma.Fd(), F_GETFD) < 0) {
        throw std::runtime_error("external FD closed");
    }
    std::cout << "outputs_get native ok hash=" << hash << " external_fd=open\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

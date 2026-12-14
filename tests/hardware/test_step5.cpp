// 板端 DMA-BUF 零拷贝交替帧与连续换槽回归测试:
// 验证绑定缓存复用、移动上下文、换槽重绑、原生输出逐字节一致、严禁静默回退与逆序释放
#include "edgeflow/backend/dma_tensor.h"
#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/rga_preprocessor.h"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace edgeflow;

namespace {

void check(const Status& s) {
    if (!s.ok()) {
        throw std::runtime_error(s.message());
    }
}

void require(bool value, const char* msg) {
    if (!value) {
        throw std::runtime_error(msg);
    }
}

void alternate(const char* model, const char* jpeg, bool stress) {
    ModelConfig cfg;
    cfg.model_path = model;
    cfg.backend_options["output_mode"] = "native";
    RknnBackend host;
    check(host.Load(cfg));
    cfg.backend_options["output_mode"] = "bad";
    require(
        host.Load(cfg).code() == ErrorCode::InvalidArgument && host.IsLoaded(),
        "invalid mode changed model"
    );

    RknnContext dma;
    check(dma.LoadFromFile(model, "", false, RknnOutputMode::Native));
    const auto& d = host.InputDescs().at(0);
    const bool detection = d.dims[1] == 640;
    for (const auto& a : host.OutputDescs()) {
        require(a.dtype == (detection ? DataType::Int8 : DataType::Float16), "wrong native type");
        if (detection) {
            require(a.quant.type == QuantType::Affine && a.quant.scale > 0, "missing affine attributes");
        }
    }

    BufferPool pool;
    BufferPoolConfig pool_cfg;
    pool_cfg.backend = BufferBackend::DmaBuf;
    pool_cfg.max_slots = 2;
    pool_cfg.max_bytes = d.ByteSize() * 2;
    check(BufferPool::Create(pool_cfg, pool));

    std::vector<Tensor> in(1);
    std::vector<Tensor> ref(1);
    std::vector<Tensor> references[2];
    std::vector<Tensor> actual;
    check(AcquireDmaTensor(pool, d, in[0]));
    const int first_fd = in[0].DmaFd();

    // 当前 RKNN 运行库需要非空映射，未映射的 DMA Tensor 必须被拦截
    {
        std::vector<Tensor> unmapped(1);
        check(Tensor::FromExternalDmaBuf(d, first_fd, nullptr, d.ByteSize(), in[0].DmaOwner(), unmapped[0]));
        require(
            dma.RunTensors(unmapped, actual).code() == ErrorCode::Unsupported && !dma.BindingCount(),
            "unmapped DMA accepted"
        );
    }

    RgbImage image;
    check(LoadJpegRgb24(jpeg, image));
    Frame real;
    Frame black;
    check(Frame::FromHostView(
        { image.width, image.height, PixelFormat::RGB888 },
        image.data.data(),
        image.data.size(),
        real
    ));
    check(Frame::AllocateHost(real.Desc(), black));
    std::memset(black.MutableData(), 0, black.SizeBytes());

    RgaPreprocessor rga({ false });
    PreprocessConfig prep;
    prep.dst_width = image.width;
    prep.dst_height = image.height;
    prep.output_name = d.name;

    // 奇数宽的 CPU 兜底不能静默替换已借出的 DMA 目标
    Frame odd;
    check(Frame::AllocateHost({ 853, 480, PixelFormat::RGB888 }, odd));
    require(
        RgaPreprocessor().Run(odd, prep, in[0]).code() == ErrorCode::Unsupported && in[0].DmaFd() == first_fd,
        "silent fallback"
    );

    ProcessSample before;
    ProcessSample after;
    const void* storage = nullptr;
    constexpr int warmup = 20;
    constexpr int runs = 1000;
    const int frames = stress ? warmup + runs : 8;
    std::size_t expected_bindings = 1;
    for (int i = 0; i < frames; ++i) {
        if (i == warmup) {
            check(ProcessProbe::CollectSelf(before));
            check(ProcessProbe::CollectSelf(before));
        }
        // 先验证复用，再验证移动上下文，再验证换槽重绑
        if (i == 2) {
            RknnContext moved(std::move(dma));
            dma = std::move(moved);
        }
        if (i == 4 || i >= 8) {
            const int old_fd = in[0].DmaFd();
            check(AcquireDmaTensor(pool, d, in[0]));
            require(old_fd != in[0].DmaFd(), "expected another slot");
            ++expected_bindings;
        }
        const auto index = i < 8 ? i % 2 : (i + i / 2) % 2;
        const Frame& frame = index ? black : real;
        auto& expected = references[index];
        if (expected.empty()) {
            check(rga.Run(frame, prep, ref[0]));
            check(host.Run(ref, expected));
        }
        check(rga.Run(frame, prep, in[0]));
        check(dma.RunTensors(in, actual));
        require(dma.BindingCount() == expected_bindings, "binding cache miss");
        require(pool.Stats().in_use_slots == 1, "previous binding still holds a slot");
        require(expected.size() == actual.size() && !actual.empty(), "output count mismatch");
        for (std::size_t k = 0; k < expected.size(); ++k) {
            const auto& a = actual[k];
            const auto& b = expected[k];
            require(
                a.SizeBytes() == b.SizeBytes() && a.Desc().quant == b.Desc().quant &&
                    std::memcmp(a.RawData(), b.RawData(), a.SizeBytes()) == 0,
                "Host/DMA samples differ"
            );
        }
        const auto* data = static_cast<const std::uint8_t*>(actual.front().RawData());
        if (i == 0) {
            storage = data;
        }
        require(storage == data, "preallocated output changed");
        if (i == 1) {
            require(std::memcmp(references[0][0].RawData(), data, actual[0].SizeBytes()) != 0, "stale frame");
        }
    }

    if (stress) {
        check(ProcessProbe::CollectSelf(after));
        const auto delta = ProcessProbe::ComputeDelta(before, after);
        std::cout << model << " rebinds=" << runs
                  << " open_fds_delta=" << delta.open_fds_delta
                  << " vm_rss_delta_kib=" << delta.vm_rss_delta_kib << '\n';
        require(!delta.open_fds_delta && !delta.vm_rss_delta_kib, "resource delta on rebind");
    }

    // 绑定过 DMA 输入后，禁止不重载模型直接切回 Host 输入
    require(dma.RunTensors(ref, actual).code() == ErrorCode::Unsupported, "silently mixed Host and DMA");

    // 校验逆序释放：in 释放后仍由 binding_ 保活，dma.Reset() 后槽位归还且外部 FD 未被关闭
    const int fd = in[0].DmaFd();
    in.clear();
    require(pool.Stats().in_use_slots == 1, "binding lost its owner");
    const auto bindings = dma.BindingCount();
    dma.Reset();
    require(pool.Stats().in_use_slots == 0 && ::fcntl(fd, F_GETFD) >= 0, "bad release order");
    std::cout << "[PASS] " << model << " frames=" << frames << " bindings=" << bindings
              << " all native bytes equal\n";
}

} // namespace

int main(int argc, char** argv) try {
    const bool stress = argc == 2 && std::strcmp(argv[1], "--stress") == 0;
    if (argc != 1 && !stress) {
        return 2;
    }
    const char* dog = "/usr/share/model/dog_224x224.jpg";
    for (auto path : { "/dev/rga", "/dev/dri/renderD129", "/dev/dma_heap/system" }) {
        if (::access(path, R_OK | W_OK) != 0) {
            return 77;
        }
    }
    for (auto path : { STEP5_YOLO, STEP5_BUS, dog, SystemProbe::kDefaultModelPath }) {
        if (::access(path, R_OK) != 0) {
            return 77;
        }
    }
    alternate(SystemProbe::kDefaultModelPath, dog, stress);
    alternate(STEP5_YOLO, STEP5_BUS, stress);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/latency_stats.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/core/status.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/metrics/benchmark.h"
#include "edgeflow/postprocess/classification.h"
#include "edgeflow/postprocess/detection.h"
#include "edgeflow/postprocess/output_values.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_failures = 0;

// 轻量断言宏：Release 模式下也不会被 NDEBUG 屏蔽
#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

/**
 * RAII 临时文件管理类：构造时写入测试字节，析构时自动删除临时文件，防止污染 /tmp
 */
class ScopedTempFile {
public:
    /**
     * 在系统临时目录下按标签与进程 PID 创建临时文件并写入字节内容
     */
    ScopedTempFile(const std::string& tag, const std::vector<std::uint8_t>& bytes) {
        const std::string filename = "edgeflow_test_" + tag + "_" + std::to_string(::getpid()) + ".tmp";
        path_ = (fs::temp_directory_path() / filename).string();
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        if (!bytes.empty()) {
            out.write(
                reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size())
            );
        }
    }

    /**
     * 析构时自动移除临时测试文件并忽略删除异常
     */
    ~ScopedTempFile() noexcept {
        std::error_code ec;
        fs::remove(path_, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    /**
     * 获取临时测试文件的完整路径
     */
    const std::string& path() const noexcept {
        return path_;
    }

private:
    std::string path_;
};

// 标准 2x2 RGB24 JFIF 测试图片（左上红、右上绿、左下蓝、右下白），不依赖任何外部文件
// clang-format off
const std::vector<std::uint8_t> kValid2x2Jpeg = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01,
    0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43,
    0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
    0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06,
    0x07, 0x09, 0x08, 0x06, 0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08,
    0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08, 0x0b, 0x0c, 0x0b, 0x0a,
    0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x02, 0x00, 0x02, 0x03,
    0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00,
    0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00,
    0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00,
    0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
    0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24,
    0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56,
    0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a,
    0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86,
    0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3,
    0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6,
    0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9,
    0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
    0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00,
    0x1f, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00,
    0x01, 0x02, 0x77, 0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31,
    0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08,
    0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
    0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
    0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55,
    0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84,
    0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa,
    0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
    0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7,
    0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xda, 0x00,
    0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xfd,
    0x60, 0xff, 0x00, 0x82, 0x70, 0x7c, 0x08, 0xf8, 0x1f, 0xe2, 0x5f, 0xf8,
    0x27, 0x8f, 0xc0, 0x5f, 0x11, 0x78, 0x8b, 0xe0, 0xd7, 0x85, 0x35, 0x0d,
    0x43, 0x50, 0xf8, 0x2f, 0xe1, 0x6b, 0x9b, 0xfb, 0xfb, 0xdf, 0x0e, 0xdb,
    0x4b, 0x35, 0xcc, 0xcf, 0xa4, 0xda, 0xb3, 0xc9, 0x23, 0xb2, 0x16, 0x77,
    0x66, 0x25, 0x8b, 0x12, 0x49, 0x24, 0x93, 0x45, 0x14, 0x57, 0xf3, 0x66,
    0x7b, 0xff, 0x00, 0x23, 0xbc, 0x57, 0xfd, 0x7c, 0x9f, 0xfe, 0x94, 0xcf,
    0xe4, 0x4e, 0x25, 0xff, 0x00, 0x92, 0x8f, 0x1b, 0xff, 0x00, 0x5f, 0x6a,
    0x7f, 0xe9, 0x6c, 0xff, 0xd9
};
// clang-format on

/**
 * 测试 Status 默认构造、Ok() 及各类错误工厂方法
 */
void TestStatus() {
    // 1. 默认构造与 Ok()
    edgeflow::Status default_ok;
    CHECK(default_ok.ok());
    CHECK(default_ok.code() == edgeflow::ErrorCode::Ok);
    CHECK(default_ok.message().empty());

    const auto ok = edgeflow::Status::Ok();
    CHECK(ok.ok());
    CHECK(ok.code() == edgeflow::ErrorCode::Ok);

    // 2. 各类错误工厂方法
    const auto invalid = edgeflow::Status::InvalidArgument("bad arg");
    CHECK(!invalid.ok());
    CHECK(invalid.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(invalid.message() == "bad arg");

    const auto not_found = edgeflow::Status::NotFound("missing");
    CHECK(not_found.code() == edgeflow::ErrorCode::NotFound);

    const auto denied = edgeflow::Status::PermissionDenied("no perm");
    CHECK(denied.code() == edgeflow::ErrorCode::PermissionDenied);

    const auto io_err = edgeflow::Status::IoError("read fail");
    CHECK(io_err.code() == edgeflow::ErrorCode::IoError);

    const auto runtime_err = edgeflow::Status::RuntimeError("npu err");
    CHECK(runtime_err.code() == edgeflow::ErrorCode::RuntimeError);

    const auto unsupported = edgeflow::Status::Unsupported("not impl");
    CHECK(unsupported.code() == edgeflow::ErrorCode::Unsupported);

    const auto timed_out = edgeflow::Status::TimedOut("deadline reached");
    CHECK(!timed_out.ok());
    CHECK(timed_out.code() == edgeflow::ErrorCode::TimedOut);
    CHECK(timed_out.message() == "deadline reached");

    const auto cancelled = edgeflow::Status::Cancelled("user cancelled");
    CHECK(!cancelled.ok());
    CHECK(cancelled.code() == edgeflow::ErrorCode::Cancelled);
    CHECK(cancelled.message() == "user cancelled");

    const auto exhausted = edgeflow::Status::ResourceExhausted("queue full");
    CHECK(!exhausted.ok());
    CHECK(exhausted.code() == edgeflow::ErrorCode::ResourceExhausted);
    CHECK(exhausted.message() == "queue full");

    const auto unavailable = edgeflow::Status::Unavailable("scheduler stopped");
    CHECK(!unavailable.ok());
    CHECK(unavailable.code() == edgeflow::ErrorCode::Unavailable);
    CHECK(unavailable.message() == "scheduler stopped");

    // 3. ErrorCodeName 名称映射
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::Ok)) == "Ok");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::InvalidArgument)) == "InvalidArgument");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::NotFound)) == "NotFound");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::PermissionDenied)) == "PermissionDenied");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::IoError)) == "IoError");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::RuntimeError)) == "RuntimeError");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::Unsupported)) == "Unsupported");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::TimedOut)) == "TimedOut");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::Cancelled)) == "Cancelled");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::ResourceExhausted)) == "ResourceExhausted");
    CHECK(std::string(edgeflow::ErrorCodeName(edgeflow::ErrorCode::Unavailable)) == "Unavailable");
    CHECK(std::string(edgeflow::ErrorCodeName(static_cast<edgeflow::ErrorCode>(999))) == "Unknown");
}

/**
 * 测试 SystemProbe::Collect 对空路径、不存在路径和目录路径的校验
 */
void TestSystemProbeModelChecks() {
    // 1. 空模型路径应返回 InvalidArgument
    edgeflow::SystemReport report;
    const auto empty_status = edgeflow::SystemProbe::Collect(report, "");
    CHECK(!empty_status.ok());
    CHECK(empty_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 2. 不存在的模型路径：Collect 本身成功，但 model.exists / readable 为 false
    const std::string missing_path = "/tmp/edgeflow_definitely_not_exist_12345.rknn";
    const auto missing_status = edgeflow::SystemProbe::Collect(report, missing_path);
    CHECK(missing_status.ok());
    CHECK(report.mem_total_mib > 0.0);
    CHECK(report.model.path == missing_path);
    CHECK(!report.model.exists);
    CHECK(!report.model.readable);
    CHECK(!report.model.writable);

    // 3. 目录不能被识别为有效普通模型文件
    const auto dir_status = edgeflow::SystemProbe::Collect(report, "/tmp");
    CHECK(dir_status.ok());
    CHECK(!report.model.exists);
    CHECK(!report.model.readable);
}

/**
 * 测试 SystemReport::to_json 的字段输出、null 处理与特殊字符转义
 */
void TestSystemReportToJson() {
    // 手工构造报告，纯离线测试 JSON 序列化与特殊字符转义
    edgeflow::SystemReport report;
    report.mem_total_mib = 4096.0;
    report.mem_available_mib = 2048.5;
    report.devices.push_back({ "/dev/dri/renderD129", true, true, true });
    report.thermal_zones.push_back({ "thermal_zone0", "soc-thermal", 42.5 });
    report.thermal_zones.push_back({ "thermal_zone1", "unknown", std::nullopt });
    report.npu_frequency_mhz = std::nullopt;
    report.model = { "/tmp/a\"b\\c\n.rknn", false, false, false };

    const std::string json = report.to_json();
    CHECK(json.find("\"memory\"") != std::string::npos);
    CHECK(json.find("\"devices\"") != std::string::npos);
    CHECK(json.find("\"thermal_zones\"") != std::string::npos);
    CHECK(json.find("\"frequency_mhz\": null") != std::string::npos);
    CHECK(json.find("\"temperature_c\": null") != std::string::npos);
    // 验证双引号、反斜杠、换行符被正确转义
    CHECK(json.find("/tmp/a\\\"b\\\\c\\n.rknn") != std::string::npos);
}

/**
 * 测试 LoadJpegRgb24 对正常 JPEG 解码及各种异常输入的错误拦截（不触发 libjpeg exit）
 */
void TestLoadJpegRgb24() {
    edgeflow::RgbImage image;

    // 1. 空路径 -> InvalidArgument
    const auto empty_status = edgeflow::LoadJpegRgb24("", image);
    CHECK(!empty_status.ok());
    CHECK(empty_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 2. 不存在的文件 -> NotFound
    const auto missing_status = edgeflow::LoadJpegRgb24("/tmp/edgeflow_missing_jpeg_98765.jpg", image);
    CHECK(!missing_status.ok());
    CHECK(missing_status.code() == edgeflow::ErrorCode::NotFound);

    // 3. 0 字节空文件 -> IoError
    ScopedTempFile empty_file("empty_jpg", {});
    const auto zero_status = edgeflow::LoadJpegRgb24(empty_file.path(), image);
    CHECK(!zero_status.ok());
    CHECK(zero_status.code() == edgeflow::ErrorCode::IoError);

    // 4. 非 JPEG 伪造内容 -> IoError（验证 setjmp/longjmp 拦截了 libjpeg 默认的 exit）
    const std::vector<std::uint8_t> fake_bytes = { 'n', 'o', 't', '_', 'j', 'p', 'g' };
    ScopedTempFile fake_file("fake_jpg", fake_bytes);
    const auto fake_status = edgeflow::LoadJpegRgb24(fake_file.path(), image);
    CHECK(!fake_status.ok());
    CHECK(fake_status.code() == edgeflow::ErrorCode::IoError);

    // 5. 截断的损坏 JPEG（仅有前 200 字节，缺少压缩图像体与 EOI） -> IoError
    const std::vector<std::uint8_t> truncated_bytes(
        kValid2x2Jpeg.begin(),
        kValid2x2Jpeg.begin() + 200
    );
    ScopedTempFile truncated_file("truncated_jpg", truncated_bytes);
    const auto truncated_status = edgeflow::LoadJpegRgb24(truncated_file.path(), image);
    CHECK(!truncated_status.ok());
    CHECK(truncated_status.code() == edgeflow::ErrorCode::IoError);

    // 6. 合法 2x2 RGB JPEG -> 成功解码为 2x2x3 = 12 字节
    ScopedTempFile valid_file("valid_jpg", kValid2x2Jpeg);
    const auto ok_status = edgeflow::LoadJpegRgb24(valid_file.path(), image);
    CHECK(ok_status.ok());
    CHECK(image.width == 2);
    CHECK(image.height == 2);
    CHECK(image.channels == 3);
    CHECK(image.data.size() == 2U * 2U * 3U);
}

/**
 * 测试 TopKPredictions 的正常排序、边界条件、
 * 非法输入及同分排序行为
 */
void TestTopKPredictions() {
    std::vector<edgeflow::ClassPrediction> predictions;

    // 1. 正常路径：4 个类别取 Top-2
    const std::vector<float> scores = {
        0.1f, 0.9f, 0.3f, 0.5f
    };
    const auto normal_status = edgeflow::TopKPredictions(scores, 2, predictions);

    CHECK(normal_status.ok());
    CHECK(predictions.size() == 2);

    if (predictions.size() == 2) {
        CHECK(predictions[0].class_id == 1);
        CHECK(predictions[0].score == 0.9f);
        CHECK(predictions[1].class_id == 3);
        CHECK(predictions[1].score == 0.5f);
    }

    // 验证原始输入没有被修改
    CHECK((scores == std::vector<float>{ 0.1f, 0.9f, 0.3f, 0.5f }));

    // 2. 空数组 -> InvalidArgument
    const auto empty_status = edgeflow::TopKPredictions(
        {}, 2, predictions
    );

    CHECK(!empty_status.ok());
    CHECK(empty_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(predictions.empty());

    // 3. k = 0 -> InvalidArgument
    const auto zero_status = edgeflow::TopKPredictions(
        scores, 0, predictions
    );

    CHECK(!zero_status.ok());
    CHECK(zero_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(predictions.empty());

    // 4. 包含 NaN -> InvalidArgument
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const auto nan_status = edgeflow::TopKPredictions(
        { 0.1f, nan, 0.9f }, 2, predictions
    );

    CHECK(!nan_status.ok());
    CHECK(nan_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(predictions.empty());

    // 5. 包含正无穷 -> InvalidArgument
    const float inf = std::numeric_limits<float>::infinity();

    const auto inf_status = edgeflow::TopKPredictions(
        { 0.1f, inf, 0.9f }, 2, predictions
    );

    CHECK(!inf_status.ok());
    CHECK(inf_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(predictions.empty());

    // 6. 包含负无穷 -> InvalidArgument
    const auto neg_inf_status = edgeflow::TopKPredictions(
        { 0.1f, -inf, 0.9f }, 2, predictions
    );

    CHECK(!neg_inf_status.ok());
    CHECK(neg_inf_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(predictions.empty());

    // 7. k 大于类别总数：3 个类别取 Top-5
    const auto oversized_status = edgeflow::TopKPredictions(
        { 0.3f, 0.9f, 0.5f }, 5, predictions
    );

    CHECK(oversized_status.ok());
    CHECK(predictions.size() == 3);

    if (predictions.size() == 3) {
        CHECK(predictions[0].class_id == 1);
        CHECK(predictions[0].score == 0.9f);
        CHECK(predictions[1].class_id == 2);
        CHECK(predictions[1].score == 0.5f);
        CHECK(predictions[2].class_id == 0);
        CHECK(predictions[2].score == 0.3f);
    }

    // 8. 分数完全相等时，下标小的排在前面
    const auto tie_status = edgeflow::TopKPredictions(
        { 0.5f, 0.9f, 0.9f, 0.5f }, 4, predictions
    );

    CHECK(tie_status.ok());
    CHECK(predictions.size() == 4);

    if (predictions.size() == 4) {
        CHECK(predictions[0].class_id == 1);
        CHECK(predictions[1].class_id == 2);
        CHECK(predictions[2].class_id == 0);
        CHECK(predictions[3].class_id == 3);
    }

    // 9. 同分截断：两个最高分相同，但只取 Top-1
    const auto cutoff_status = edgeflow::TopKPredictions(
        { 0.9f, 0.9f, 0.3f }, 1, predictions
    );

    CHECK(cutoff_status.ok());
    CHECK(predictions.size() == 1);

    if (predictions.size() == 1) {
        CHECK(predictions[0].class_id == 0);
        CHECK(predictions[0].score == 0.9f);
    }
}

/**
 * 测试 ComputeLatencyStats 的基础统计指标、
 * Nearest-rank 分位数、吞吐量及非法输入校验
 */
void TestComputeLatencyStats() {
    edgeflow::LatencyStats stats;

    // 浮点数比较允许的误差
    constexpr double kEpsilon = 1e-9;

    // 1. 正常路径：构造乱序的 1.0 到 100.0
    std::vector<double> samples(100);

    std::iota(samples.begin(), samples.end(), 1.0);

    // 固定随机种子，保证测试可复现
    std::mt19937 rng(42);
    std::shuffle(samples.begin(), samples.end(), rng);

    // 保存原始数据
    const auto original = samples;

    const auto normal_status = edgeflow::ComputeLatencyStats(
        samples, stats
    );

    CHECK(normal_status.ok());
    CHECK(stats.count == 100);

    CHECK(std::abs(stats.min_ms - 1.0) < kEpsilon);
    CHECK(std::abs(stats.max_ms - 100.0) < kEpsilon);
    CHECK(std::abs(stats.mean_ms - 50.5) < kEpsilon);

    CHECK(std::abs(stats.p50_ms - 50.0) < kEpsilon);
    CHECK(std::abs(stats.p95_ms - 95.0) < kEpsilon);
    CHECK(std::abs(stats.p99_ms - 99.0) < kEpsilon);

    CHECK(
        std::abs(stats.throughput_fps - 1000.0 / 50.5) < kEpsilon
    );

    // 验证原始输入顺序没有被修改
    CHECK(samples == original);

    // 2. 空数组 -> InvalidArgument
    const auto empty_status = edgeflow::ComputeLatencyStats(
        {}, stats
    );

    CHECK(!empty_status.ok());
    CHECK(empty_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 验证旧统计结果已经被清空
    CHECK(stats.count == 0);
    CHECK(stats.min_ms == 0.0);
    CHECK(stats.max_ms == 0.0);
    CHECK(stats.mean_ms == 0.0);
    CHECK(stats.p50_ms == 0.0);
    CHECK(stats.p95_ms == 0.0);
    CHECK(stats.p99_ms == 0.0);
    CHECK(stats.throughput_fps == 0.0);

    // 3. 单个样本：所有延迟指标均为 6.5
    const auto single_status = edgeflow::ComputeLatencyStats(
        { 6.5 }, stats
    );

    CHECK(single_status.ok());
    CHECK(stats.count == 1);

    CHECK(std::abs(stats.min_ms - 6.5) < kEpsilon);
    CHECK(std::abs(stats.max_ms - 6.5) < kEpsilon);
    CHECK(std::abs(stats.mean_ms - 6.5) < kEpsilon);

    CHECK(std::abs(stats.p50_ms - 6.5) < kEpsilon);
    CHECK(std::abs(stats.p95_ms - 6.5) < kEpsilon);
    CHECK(std::abs(stats.p99_ms - 6.5) < kEpsilon);

    CHECK(
        std::abs(stats.throughput_fps - 1000.0 / 6.5) < kEpsilon
    );

    // 4. 包含负数 -> InvalidArgument
    const auto negative_status = edgeflow::ComputeLatencyStats(
        { -1.0 }, stats
    );

    CHECK(!negative_status.ok());
    CHECK(negative_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(stats.count == 0);

    // 5. 包含 NaN -> InvalidArgument
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const auto nan_status = edgeflow::ComputeLatencyStats(
        { 1.0, nan, 3.0 }, stats
    );

    CHECK(!nan_status.ok());
    CHECK(nan_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 6. 包含正无穷 -> InvalidArgument
    const double inf = std::numeric_limits<double>::infinity();

    const auto inf_status = edgeflow::ComputeLatencyStats(
        { 1.0, inf, 3.0 }, stats
    );

    CHECK(!inf_status.ok());
    CHECK(inf_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 7. 包含负无穷 -> InvalidArgument
    const auto neg_inf_status = edgeflow::ComputeLatencyStats(
        { 1.0, -inf, 3.0 }, stats
    );

    CHECK(!neg_inf_status.ok());
    CHECK(neg_inf_status.code() == edgeflow::ErrorCode::InvalidArgument);

    // 8. 所有样本均为 0，避免计算 FPS 时出现除零
    const auto zero_status = edgeflow::ComputeLatencyStats(
        { 0.0, 0.0, 0.0 }, stats
    );

    CHECK(zero_status.ok());
    CHECK(stats.count == 3);
    CHECK(stats.min_ms == 0.0);
    CHECK(stats.max_ms == 0.0);
    CHECK(stats.mean_ms == 0.0);
    CHECK(stats.p50_ms == 0.0);
    CHECK(stats.p95_ms == 0.0);
    CHECK(stats.p99_ms == 0.0);
    CHECK(stats.throughput_fps == 0.0);

    // 9. 偶数样本：验证 Nearest-rank 分位数计算
    const auto even_status = edgeflow::ComputeLatencyStats(
        { 40.0, 10.0, 30.0, 20.0 }, stats
    );

    CHECK(even_status.ok());
    CHECK(stats.count == 4);
    CHECK(std::abs(stats.mean_ms - 25.0) < kEpsilon);
    CHECK(std::abs(stats.p50_ms - 20.0) < kEpsilon);
    CHECK(std::abs(stats.p95_ms - 40.0) < kEpsilon);
    CHECK(std::abs(stats.p99_ms - 40.0) < kEpsilon);
}
/** 测试张量描述、分配、类型安全、布尔字节校验及移动语义。 */
void TestTensorDescAndAllocation() {
    using namespace edgeflow;
    const TensorDesc desc{ "x", { 1, 2, 3 }, DataType::Float32, TensorFormat::NCHW };
    CHECK(desc.NumElements() == 6);
    CHECK(desc.ByteSize() == 24);

    const auto max_dim = std::numeric_limits<std::uint32_t>::max();
    const TensorDesc empty{ "empty", {}, DataType::Float32, TensorFormat::NCHW };
    const TensorDesc zero{ "zero", { 1, 0, 3 }, DataType::Float32, TensorFormat::NCHW };
    const TensorDesc unknown{ "unknown", { 1, 2, 3 }, DataType::Unknown, TensorFormat::NCHW };
    const TensorDesc elem_overflow{ "overflow", { max_dim, max_dim, max_dim }, DataType::UInt8, TensorFormat::Undefined };
    const TensorDesc byte_overflow{ "overflow", { max_dim, max_dim }, DataType::Float32, TensorFormat::Undefined };
    CHECK(empty.NumElements() == 0);
    CHECK(zero.NumElements() == 0);
    CHECK(unknown.NumElements() == 6);
    CHECK(elem_overflow.NumElements() == 0);
    if constexpr (sizeof(std::size_t) == 8) {
        CHECK(byte_overflow.NumElements() != 0);
    }
    for (const auto& bad : { empty, zero, unknown, elem_overflow, byte_overflow }) {
        CHECK(bad.ByteSize() == 0);
        Tensor tensor;
        CHECK(Tensor::Allocate(bad, tensor).code() == ErrorCode::InvalidArgument);
    }

    Tensor src;
    CHECK(src.Validate().code() == ErrorCode::InvalidArgument);
    CHECK(src.SizeBytes() == 0);
    CHECK(src.Data<float>() == nullptr);
    CHECK(src.RawMutableData() == nullptr);
    const auto allocated = Tensor::Allocate(desc, src);
    CHECK(allocated.ok());
    if (!allocated.ok())
        return;
    CHECK(src.Validate().ok());
    CHECK(src.SizeBytes() == 24);
    CHECK(src.RawMutableData() != nullptr);
    CHECK(src.RawMutableData() == static_cast<const void*>(src.Data<float>()));
    auto* writable = src.MutableData<float>();
    CHECK(writable != nullptr);
    if (!writable)
        return;
    // 验证 Allocate 默认全量清零
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK(writable[i] == 0.0f);
    }
    const float values[] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f };
    std::copy(std::begin(values), std::end(values), writable);
    const auto* readable = src.Data<float>();
    CHECK(readable != nullptr);
    if (readable)
        CHECK(std::equal(std::begin(values), std::end(values), readable));
    CHECK(src.Data<std::uint8_t>() == nullptr);
    CHECK(src.MutableData<std::uint8_t>() == nullptr);

    // 验证 AllocateUninitialized 分配、覆写与 Bool 强制安全清零
    Tensor uninit_float;
    CHECK(Tensor::AllocateUninitialized(desc, uninit_float).ok());
    CHECK(uninit_float.Validate().ok());
    CHECK(uninit_float.SizeBytes() == 24);
    CHECK(uninit_float.RawMutableData() != nullptr);
    if (auto* dst = uninit_float.MutableData<float>()) {
        std::copy(std::begin(values), std::end(values), dst);
        CHECK(std::equal(std::begin(values), std::end(values), uninit_float.Data<float>()));
    }
    Tensor uninit_bool;
    const TensorDesc uninit_bool_desc{ "uninit_flags", { 4 }, DataType::Bool, TensorFormat::Undefined };
    CHECK(Tensor::AllocateUninitialized(uninit_bool_desc, uninit_bool).ok());
    if (const auto* b = uninit_bool.Data<bool>()) {
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(b[i] == false);
        }
    }

    Tensor copied;
    CHECK(Tensor::FromBytes(desc, nullptr, sizeof(values), copied).code() == ErrorCode::InvalidArgument);
    CHECK(Tensor::FromBytes(desc, values, sizeof(values) - 1, copied).code() == ErrorCode::InvalidArgument);
    const auto copy_status = Tensor::FromBytes(desc, values, sizeof(values), copied);
    CHECK(copy_status.ok());
    if (copy_status.ok()) {
        const auto* data = copied.Data<float>();
        CHECK(data != nullptr);
        if (data)
            CHECK(std::equal(std::begin(values), std::end(values), data));
        CHECK(copied.RawData() != static_cast<const void*>(values));
    }

    const TensorDesc bool_desc{ "flags", { 2 }, DataType::Bool, TensorFormat::Undefined };
    const std::uint8_t valid_bool[] = { 0, 1 };
    const std::uint8_t invalid_bool[] = { 0, 2 };
    Tensor flags;
    const auto bool_status = Tensor::FromBytes(bool_desc, valid_bool, sizeof(valid_bool), flags);
    CHECK(bool_status.ok());
    if (bool_status.ok()) {
        const auto* data = flags.Data<bool>();
        CHECK(data != nullptr);
        if (data) {
            CHECK(!data[0]);
            CHECK(data[1]);
        }
    }
    CHECK(Tensor::FromBytes(bool_desc, invalid_bool, sizeof(invalid_bool), flags).code() == ErrorCode::InvalidArgument);

    Tensor moved(std::move(src));
    CHECK(src.SizeBytes() == 0);
    CHECK(src.RawData() == nullptr);
    CHECK(!src.Validate().ok());
    CHECK(moved.Validate().ok());
    CHECK(moved.SizeBytes() == sizeof(values));
    const auto* moved_data = moved.Data<float>();
    CHECK(moved_data != nullptr);
    if (moved_data)
        CHECK(std::equal(std::begin(values), std::end(values), moved_data));
}

// Tensor 不可拷贝：先分配，再移动到 vector 中。
bool AppendAllocatedTensor(const edgeflow::TensorDesc& desc, std::vector<edgeflow::Tensor>& tensors) {
    edgeflow::Tensor tensor;
    const auto status = edgeflow::Tensor::Allocate(desc, tensor);
    CHECK(status.ok());
    if (!status.ok())
        return false;
    tensors.push_back(std::move(tensor));
    return true;
}

/** 测试 MockBackend 生命周期、加载参数及输入契约。 */
void TestMockBackendLifecycleAndErrorPaths() {
    using namespace edgeflow;
    MockBackend backend;
    std::vector<Tensor> inputs, outputs;
    CHECK(!backend.IsLoaded());
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::RuntimeError);

    ModelConfig config;
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    config.model_path = "virtual/mock.rknn";
    config.expected_sha256 = "not_64_hex";
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    config.expected_sha256 = std::string(64, 'a');
    CHECK(backend.Load(config).code() == ErrorCode::RuntimeError);
    config.expected_sha256.clear();

    const auto check_option = [&](const char* key, const char* value) {
        ModelConfig bad = config;
        bad.backend_options[key] = value;
        CHECK(backend.Load(bad).code() == ErrorCode::InvalidArgument);
        CHECK(!backend.IsLoaded());
    };
    check_option("unknown", "1");
    check_option("num_outputs", "0");
    check_option("num_outputs", "65");
    check_option("num_outputs", "abc");
    check_option("fail_run", "yes");

    MockBackendSpec file_spec;
    file_spec.check_model_file_exists = true;
    MockBackend file_backend(file_spec);
    ScopedTempFile model("mock_model", { 1, 2, 3 });
    ModelConfig file_config;
    // 使用不存在的同级路径，避免 ENOTDIR 与 NotFound 混淆。
    file_config.model_path = model.path() + ".missing";
    CHECK(file_backend.Load(file_config).code() == ErrorCode::NotFound);
    file_config.model_path = "/tmp";
    CHECK(file_backend.Load(file_config).code() == ErrorCode::InvalidArgument);
    file_config.model_path = model.path();
    CHECK(file_backend.Load(file_config).ok());
    CHECK(file_backend.IsLoaded());

    const auto load = backend.Load(config);
    CHECK(load.ok());
    if (!load.ok())
        return;
    CHECK(backend.IsLoaded());
    CHECK(backend.InputDescs().size() == 1);
    if (backend.InputDescs().size() != 1)
        return;
    const auto expected = backend.InputDescs().front();
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::InvalidArgument);
    if (!AppendAllocatedTensor(expected, inputs))
        return;
    CHECK(backend.Run(inputs, inputs).code() == ErrorCode::InvalidArgument);
    CHECK(inputs.size() == 1);
    if (inputs.size() != 1)
        return;
    CHECK(inputs.front().Validate().ok());
    if (!AppendAllocatedTensor(expected, inputs))
        return;
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::InvalidArgument);
    inputs.clear();

    // 分别只修改 shape、dtype、format；防止一种错误掩盖另一种错误。
    const TensorDesc wrong_descs[] = {
        { expected.name, { 1, 112, 448, 3 }, DataType::UInt8, TensorFormat::NHWC },
        { expected.name, expected.dims, DataType::Float32, TensorFormat::NHWC },
        { expected.name, expected.dims, DataType::UInt8, TensorFormat::NCHW }
    };
    for (const auto& wrong : wrong_descs) {
        if (!AppendAllocatedTensor(wrong, inputs))
            return;
        CHECK(backend.Run(inputs, outputs).code() == ErrorCode::InvalidArgument);
        CHECK(backend.run_count() == 0);
        inputs.clear();
    }
    inputs.emplace_back(); // 未初始化的 Tensor
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::InvalidArgument);
    CHECK(backend.run_count() == 0);
    inputs.clear();

    if (!AppendAllocatedTensor(expected, inputs))
        return;
    CHECK(backend.Run(inputs, outputs).ok());
    CHECK(backend.run_count() == 1);
    backend.Reset();
    backend.Reset(); // Reset 应当幂等
    CHECK(!backend.IsLoaded());
    CHECK(backend.InputDescs().empty());
    CHECK(backend.OutputDescs().empty());
    CHECK(backend.run_count() == 0);
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::RuntimeError);
}

/** 测试失败 Load 不破坏旧状态以及两种故障注入方式。 */
void TestMockBackendFaultInjectionAndStrongGuarantee() {
    using namespace edgeflow;
    MockBackend backend;
    ModelConfig config;
    config.model_path = "virtual/mock.rknn";
    const auto load = backend.Load(config);
    CHECK(load.ok());
    if (!load.ok())
        return;
    CHECK(backend.InputDescs().size() == 1);
    if (backend.InputDescs().size() != 1)
        return;
    std::vector<Tensor> inputs, outputs;
    if (!AppendAllocatedTensor(backend.InputDescs().front(), inputs))
        return;
    const auto run = backend.Run(inputs, outputs);
    CHECK(run.ok());
    if (!run.ok())
        return;
    CHECK(backend.run_count() == 1);
    CHECK(!outputs.empty());

    ModelConfig bad = config;
    bad.model_path.clear();
    CHECK(backend.Load(bad).code() == ErrorCode::InvalidArgument);
    CHECK(backend.IsLoaded());
    CHECK(backend.InputDescs().size() == 1);
    CHECK(backend.OutputDescs().size() == 1);
    CHECK(backend.run_count() == 1);
    CHECK(backend.Run(inputs, outputs).ok());
    CHECK(backend.run_count() == 2);

    ModelConfig fail = config;
    fail.backend_options["fail_run"] = "true";
    const auto fail_load = backend.Load(fail);
    CHECK(fail_load.ok());
    if (!fail_load.ok())
        return;
    outputs.clear();
    if (!AppendAllocatedTensor({ "stale", { 1 }, DataType::Float32, TensorFormat::Undefined }, outputs))
        return;
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::RuntimeError);
    CHECK(outputs.empty());
    CHECK(backend.run_count() == 0);

    MockBackendSpec load_spec;
    load_spec.forced_load_status = Status::PermissionDenied("injected load error");
    MockBackend load_backend(load_spec);
    const auto injected_load = load_backend.Load(config);
    CHECK(injected_load.code() == ErrorCode::PermissionDenied);
    CHECK(injected_load.message() == "injected load error");
    CHECK(!load_backend.IsLoaded());

    MockBackendSpec run_spec;
    run_spec.forced_run_status = Status::IoError("injected run error");
    MockBackend run_backend(run_spec);
    const auto run_load = run_backend.Load(config);
    CHECK(run_load.ok());
    if (!run_load.ok())
        return;
    if (!AppendAllocatedTensor({ "stale", { 1 }, DataType::Float32, TensorFormat::Undefined }, outputs))
        return;
    const auto injected_run = run_backend.Run(inputs, outputs);
    CHECK(injected_run.code() == ErrorCode::IoError);
    CHECK(injected_run.message() == "injected run error");
    CHECK(outputs.empty());
    CHECK(run_backend.run_count() == 0);
}

/** 通过统一接口模拟三输出检测模型，并检查所有元素的确定性。 */
void TestMockBackendMultiOutputPolymorphism() {
    using namespace edgeflow;
    MockBackendSpec spec;
    spec.input_descs = { { "images", { 1, 640, 640, 3 }, DataType::UInt8, TensorFormat::NHWC } };
    spec.output_descs = {
        { "head_80", { 1, 84, 80, 80 }, DataType::Float32, TensorFormat::NCHW },
        { "head_40", { 1, 84, 40, 40 }, DataType::Float32, TensorFormat::NCHW },
        { "head_20", { 1, 84, 20, 20 }, DataType::Float32, TensorFormat::NCHW }
    };
    std::unique_ptr<IInferenceBackend> backend = std::make_unique<MockBackend>(spec);
    CHECK(backend->Capabilities().backend_name == "mock");
    CHECK(backend->Capabilities().supports_multi_output);
    ModelConfig config;
    config.model_path = "virtual/yolov8.rknn";
    const auto load = backend->Load(config);
    CHECK(load.ok());
    if (!load.ok())
        return;
    CHECK(backend->InputDescs().size() == 1);
    CHECK(backend->OutputDescs().size() == 3);
    std::vector<Tensor> inputs, outputs, again;
    if (!AppendAllocatedTensor(spec.input_descs.front(), inputs))
        return;
    auto* pixels = inputs.front().MutableData<std::uint8_t>();
    CHECK(pixels != nullptr);
    if (!pixels)
        return;
    pixels[0] = 42;
    const auto first = backend->Run(inputs, outputs);
    const auto second = backend->Run(inputs, again);
    CHECK(first.ok());
    CHECK(second.ok());
    if (!first.ok() || !second.ok())
        return;
    CHECK(outputs.size() == 3);
    CHECK(again.size() == 3);
    if (outputs.size() != 3 || again.size() != 3)
        return;
    for (std::size_t i = 0; i < spec.output_descs.size(); ++i) {
        const auto& expected = spec.output_descs[i];
        const auto& a = outputs[i];
        const auto& b = again[i];
        CHECK(a.Validate().ok());
        CHECK(b.Validate().ok());
        CHECK(a.Desc().dims == expected.dims);
        CHECK(b.Desc().dims == expected.dims);
        CHECK(a.Desc().dtype == DataType::Float32);
        CHECK(b.Desc().dtype == DataType::Float32);
        CHECK(a.Desc().fmt == expected.fmt);
        CHECK(b.Desc().fmt == expected.fmt);
        CHECK(a.SizeBytes() == expected.ByteSize());
        CHECK(b.SizeBytes() == expected.ByteSize());
        const auto* pa = a.Data<float>();
        const auto* pb = b.Data<float>();
        CHECK(pa != nullptr);
        CHECK(pb != nullptr);
        if (!pa || !pb || a.SizeBytes() != expected.ByteSize() || b.SizeBytes() != expected.ByteSize())
            continue;
        const auto n = expected.NumElements();
        CHECK(std::all_of(pa, pa + n, [](float x) {
            return std::isfinite(x);
        }));
        CHECK(std::all_of(pb, pb + n, [](float x) {
            return std::isfinite(x);
        }));
        CHECK(std::equal(pa, pa + n, pb));
    }
    // 用默认只有一个输出的 Mock，确保覆盖选项真的改变了数量。
    MockBackend dynamic_backend;
    const auto base_load = dynamic_backend.Load(config);
    CHECK(base_load.ok());
    if (!base_load.ok())
        return;
    CHECK(dynamic_backend.OutputDescs().size() == 1);
    config.backend_options["num_outputs"] = "3";
    const auto dynamic_load = dynamic_backend.Load(config);
    CHECK(dynamic_load.ok());
    if (dynamic_load.ok())
        CHECK(dynamic_backend.OutputDescs().size() == 3);
}

/**
 * RAII 临时目录管理类：用于在离线单测中模拟 fd 目录，析构时自动递归清理
 */
class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& tag) {
        const std::string dirname = "edgeflow_test_dir_" + tag + "_" + std::to_string(::getpid());
        path_ = fs::temp_directory_path() / dirname;
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_, ec);
    }

    ~ScopedTempDir() noexcept {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    const fs::path& path() const noexcept {
        return path_;
    }

    void TouchEntry(const std::string& name) const {
        std::ofstream out(path_ / name, std::ios::binary | std::ios::trunc);
    }

private:
    fs::path path_;
};

/**
 * RAII 管道句柄守卫：确保测试异常退出时也不会泄漏内核 pipe fd
 */
class ScopedPipe {
public:
    ScopedPipe() noexcept = default;
    ~ScopedPipe() noexcept {
        CloseAll();
    }
    ScopedPipe(const ScopedPipe&) = delete;
    ScopedPipe& operator=(const ScopedPipe&) = delete;

    bool Open() noexcept {
        CloseAll();
        return ::pipe(fds_) == 0;
    }

    void CloseAll() noexcept {
        for (int& fd : fds_) {
            if (fd >= 0) {
                (void)::close(fd);
                fd = -1;
            }
        }
    }

private:
    int fds_[2] = { -1, -1 };
};

/** 测试 FIPS 180-4 标准向量、流式分块一致性、十六进制规范化及文件/MockBackend 校验。 */
void TestSha256AndFileVerification() {
    using namespace edgeflow;

    // 1. NIST FIPS 180-4 标准测试向量（空串、"abc" 及 56 字节跨双块填充边界）
    CHECK(
        ComputeSha256Hex("", 0) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    CHECK(
        ComputeSha256Hex("abc", 3) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    const std::string msg_56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(msg_56.size() == 56U);
    CHECK(
        ComputeSha256Hex(msg_56.data(), msg_56.size()) ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // 非法空指针但非零长度保护
    CHECK(ComputeSha256Hex(nullptr, 4).empty());

    // 2. 流式增量 Update（逐字节 / 7 字节步长）、Finalize 幂等与 Reset 复用
    std::vector<std::uint8_t> pattern(300);
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xffU);
    }
    const std::string one_shot = ComputeSha256Hex(pattern.data(), pattern.size());

    Sha256 byte_by_byte;
    for (std::uint8_t b : pattern) {
        byte_by_byte.Update(&b, 1);
    }
    const std::string stream_1 = byte_by_byte.FinalizeHex();
    const std::string stream_1_again = byte_by_byte.FinalizeHex();
    CHECK(stream_1 == one_shot);
    CHECK(stream_1_again == one_shot);
    // Finalize 之后继续 Update 应被忽略，直到显式 Reset
    byte_by_byte.Update("x", 1);
    CHECK(byte_by_byte.FinalizeHex() == one_shot);
    byte_by_byte.Reset();
    byte_by_byte.Update("abc", 3);
    CHECK(
        byte_by_byte.FinalizeHex() ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    Sha256 step_7;
    for (std::size_t offset = 0; offset < pattern.size(); offset += 7) {
        const std::size_t chunk = std::min<std::size_t>(7, pattern.size() - offset);
        step_7.Update(pattern.data() + offset, chunk);
    }
    CHECK(step_7.FinalizeHex() == one_shot);

    // 3. NormalizeSha256Hex：大小写转换、自引用安全与非法格式拦截
    std::string normalized = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
    CHECK(NormalizeSha256Hex(normalized, normalized).ok());
    CHECK(normalized == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(NormalizeSha256Hex("", normalized).code() == ErrorCode::InvalidArgument);
    CHECK(normalized.empty());
    CHECK(NormalizeSha256Hex(std::string(63, 'a'), normalized).code() == ErrorCode::InvalidArgument);
    CHECK(NormalizeSha256Hex(std::string(65, 'a'), normalized).code() == ErrorCode::InvalidArgument);
    CHECK(NormalizeSha256Hex(std::string(63, 'a') + "g", normalized).code() == ErrorCode::InvalidArgument);

    // 4. ComputeFileSha256Hex：错误路径与跨 64 KiB 分块大文件流式校验
    std::string file_hex;
    CHECK(ComputeFileSha256Hex("", file_hex).code() == ErrorCode::InvalidArgument);
    CHECK(ComputeFileSha256Hex("/tmp/edgeflow_missing_sha256_file.bin", file_hex).code() == ErrorCode::NotFound);
    CHECK(ComputeFileSha256Hex("/tmp", file_hex).code() == ErrorCode::InvalidArgument);

    std::vector<std::uint8_t> large_bytes(70000);
    for (std::size_t i = 0; i < large_bytes.size(); ++i) {
        large_bytes[i] = static_cast<std::uint8_t>((i * 73U + 5U) & 0xffU);
    }
    const std::string expected_large_hex = ComputeSha256Hex(large_bytes.data(), large_bytes.size());
    ScopedTempFile large_file("sha256_70k", large_bytes);
    CHECK(ComputeFileSha256Hex(large_file.path(), file_hex).ok());
    CHECK(file_hex == expected_large_hex);

    // 5. MockBackend 按需 SHA-256（默认跳过 / compute_model_sha256 显式计算 / expected_sha256 强制校验）
    std::string upper_large_hex = expected_large_hex;
    std::transform(upper_large_hex.begin(), upper_large_hex.end(), upper_large_hex.begin(), [](unsigned char c) {
        return static_cast<char>((c >= 'a' && c <= 'f') ? (c - 'a' + 'A') : c);
    });
    MockBackendSpec file_spec;
    file_spec.check_model_file_exists = true;
    MockBackend file_backend(file_spec);

    // 5.1 真实文件：默认不传 expected_sha256 且 compute_model_sha256=false 时跳过哈希，但仍校验文件存在性
    ModelConfig file_fast_cfg;
    file_fast_cfg.model_path = large_file.path();
    CHECK(file_backend.Load(file_fast_cfg).ok());
    CHECK(file_backend.model_sha256().empty());

    // 5.2 真实文件：显式开启 compute_model_sha256=true 计算指纹
    file_fast_cfg.compute_model_sha256 = true;
    CHECK(file_backend.Load(file_fast_cfg).ok());
    CHECK(file_backend.model_sha256() == expected_large_hex);

    // 5.3 真实文件：传 expected_sha256（含大写兼容）即使 compute_model_sha256=false 也强制校验
    ModelConfig file_cfg;
    file_cfg.model_path = large_file.path();
    file_cfg.expected_sha256 = upper_large_hex;
    CHECK(file_backend.Load(file_cfg).ok());
    CHECK(file_backend.model_sha256() == expected_large_hex);
    file_cfg.expected_sha256.back() = (expected_large_hex.back() == '0' ? '1' : '0');
    CHECK(file_backend.Load(file_cfg).code() == ErrorCode::RuntimeError);
    // 强保证：校验失败后原已加载状态与哈希保持不变
    CHECK(file_backend.IsLoaded());
    CHECK(file_backend.model_sha256() == expected_large_hex);

    // 5.4 纯内存虚拟模型：默认跳过 / 显式计算 / 期望值校验
    MockBackendSpec sim_spec;
    sim_spec.simulated_model_sha256 = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
    MockBackend sim_backend(sim_spec);
    ModelConfig sim_fast_cfg;
    sim_fast_cfg.model_path = "virtual/model.rknn";
    CHECK(sim_backend.Load(sim_fast_cfg).ok());
    CHECK(sim_backend.model_sha256().empty());
    sim_fast_cfg.compute_model_sha256 = true;
    CHECK(sim_backend.Load(sim_fast_cfg).ok());
    CHECK(sim_backend.model_sha256() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    ModelConfig sim_cfg;
    sim_cfg.model_path = "virtual/model.rknn";
    sim_cfg.expected_sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    CHECK(sim_backend.Load(sim_cfg).ok());
    CHECK(sim_backend.model_sha256() == sim_cfg.expected_sha256);
    sim_backend.Reset();
    CHECK(sim_backend.model_sha256().empty());
}

/** 测试 ProcessProbe 离线解析、负向差值计算及真实 /proc/self 句柄泄漏检测。 */
void TestProcessProbeAndFdLeakDetection() {
    using namespace edgeflow;

    ProcessSample sample;
    CHECK(ProcessProbe::CollectFromPaths("", "/proc/self/fd", sample).code() == ErrorCode::InvalidArgument);
    CHECK(ProcessProbe::CollectFromPaths("/proc/self/status", "", sample).code() == ErrorCode::InvalidArgument);
    CHECK(ProcessProbe::CollectFromPaths("/tmp/edgeflow_no_such_status", "/proc/self/fd", sample).code() == ErrorCode::IoError);

    // 1. 构造离线伪造 status 文件与模拟 fd 目录
    ScopedTempDir fake_fd_dir("fake_fds");
    fake_fd_dir.TouchEntry("0");
    fake_fd_dir.TouchEntry("1");
    fake_fd_dir.TouchEntry("2");
    fake_fd_dir.TouchEntry("15");
    fake_fd_dir.TouchEntry("01");    // 前导 0 非标准 fd 名，应忽略
    fake_fd_dir.TouchEntry("notes"); // 非数字文件名，应忽略

    const std::string valid_status_text =
        "Name:\tedgeflow\n"
        "VmPeak:\t   16384 kB\n"
        "VmHWM:\t    8192 kB\n"
        "VmRSS:\t    4096 kB\n"
        "Threads:\t1\n";
    ScopedTempFile valid_status(
        "status_ok",
        std::vector<std::uint8_t>(valid_status_text.begin(), valid_status_text.end())
    );
    const auto parsed_status = ProcessProbe::CollectFromPaths(
        valid_status.path(), fake_fd_dir.path().string(), sample
    );
    CHECK(parsed_status.ok());
    if (parsed_status.ok()) {
        CHECK(sample.vm_rss_kib == 4096U);
        CHECK(sample.vm_hwm_kib == 8192U);
        CHECK(sample.open_fds == 4U);
    }

    // 缺少 VmHWM、单位错误、数值非法均应返回 IoError
    for (const std::string& bad_text : {
             std::string("VmRSS:\t 4096 kB\n"),
             std::string("VmRSS:\t 4096 MB\nVmHWM:\t 8192 kB\n"),
             std::string("VmRSS:\t 4096 kB extra\nVmHWM:\t 8192 kB\n"),
             std::string("VmRSS:\t not_num kB\nVmHWM:\t 8192 kB\n"),
         }) {
        ScopedTempFile bad_status(
            "status_bad",
            std::vector<std::uint8_t>(bad_text.begin(), bad_text.end())
        );
        CHECK(
            ProcessProbe::CollectFromPaths(bad_status.path(), fake_fd_dir.path().string(), sample).code() ==
            ErrorCode::IoError
        );
    }

    // 2. 有符号差值计算（验证压测后 RSS 下降或 FD 减少时不会无符号下溢，以及 CPU 使用率计算）
    const ProcessSample before_mock{ 2048U, 6000U, 10U, 100.0, 20.0 };
    const ProcessSample after_mock{ 1948U, 5800U, 8U, 160.0, 40.0 };
    const ProcessDelta mock_delta = ProcessProbe::ComputeDelta(before_mock, after_mock, 200.0);
    CHECK(mock_delta.vm_rss_delta_kib == -100);
    CHECK(mock_delta.peak_vm_hwm_kib == 6000U);
    CHECK(mock_delta.open_fds_delta == -2);
    CHECK(std::fabs(mock_delta.cpu_user_ms - 60.0) < 1e-6);
    CHECK(std::fabs(mock_delta.cpu_sys_ms - 20.0) < 1e-6);
    CHECK(std::fabs(mock_delta.cpu_total_ms - 80.0) < 1e-6);
    CHECK(std::fabs(mock_delta.cpu_usage_pct - 40.0) < 1e-6);
    // total_wall_ms <= 0 或时间倒退均安全归零
    const ProcessDelta zero_wall_delta = ProcessProbe::ComputeDelta(after_mock, before_mock, 0.0);
    CHECK(zero_wall_delta.cpu_user_ms == 0.0);
    CHECK(zero_wall_delta.cpu_sys_ms == 0.0);
    CHECK(zero_wall_delta.cpu_total_ms == 0.0);
    CHECK(zero_wall_delta.cpu_usage_pct == 0.0);

    // 2.5 解析 /sys/kernel/debug/rknpu/load 文本（单核 / 双核 / 三核 / 无空格 / 异常输入）
    const auto dual_core_load = SystemProbe::ParseRknpuLoad("NPU load:  Core0: 45%, Core1: 43%,\n");
    CHECK(dual_core_load.has_value() && std::fabs(*dual_core_load - 44.0) < 1e-6);
    const auto compact_load = SystemProbe::ParseRknpuLoad("NPU load: Core0:30%, Core1:60%, Core2:90%,");
    CHECK(compact_load.has_value() && std::fabs(*compact_load - 60.0) < 1e-6);
    const auto single_load = SystemProbe::ParseRknpuLoad("NPU load:  0%");
    CHECK(single_load.has_value() && std::fabs(*single_load - 0.0) < 1e-6);
    CHECK(!SystemProbe::ParseRknpuLoad("").has_value());
    CHECK(!SystemProbe::ParseRknpuLoad("NPU load: Core0: 150%, Core1: -5%,").has_value());
    CHECK(!SystemProbe::ParseRknpuLoad("NPU load: NaN%").has_value());

    // 3. 真实 /proc/self 采样与 ::pipe 双句柄增减精确检测（验证已扣除采样器自身 dirfd）
    ProcessSample before{}, during{}, after{};
    const auto before_st = ProcessProbe::CollectSelf(before);
    CHECK(before_st.ok());
    if (!before_st.ok()) {
        return;
    }
    CHECK(before.vm_rss_kib > 0U);
    CHECK(before.vm_hwm_kib >= before.vm_rss_kib);
    CHECK(before.open_fds >= 3U);
    CHECK(before.cpu_user_ms >= 0.0 && std::isfinite(before.cpu_user_ms));
    CHECK(before.cpu_sys_ms >= 0.0 && std::isfinite(before.cpu_sys_ms));

    ScopedPipe test_pipe;
    CHECK(test_pipe.Open());
    const auto during_st = ProcessProbe::CollectSelf(during);
    CHECK(during_st.ok());
    if (during_st.ok()) {
        CHECK(during.open_fds == before.open_fds + 2U);
        CHECK(ProcessProbe::ComputeDelta(before, during).open_fds_delta == 2);
    }

    test_pipe.CloseAll();
    const auto after_st = ProcessProbe::CollectSelf(after);
    CHECK(after_st.ok());
    if (after_st.ok()) {
        const ProcessDelta real_delta = ProcessProbe::ComputeDelta(before, after);
        CHECK(after.open_fds == before.open_fds);
        CHECK(real_delta.open_fds_delta == 0);
        CHECK(real_delta.peak_vm_hwm_kib >= before.vm_hwm_kib);
    }
}

/** 测试通用压测引擎 RunBenchmark 的参数拦截、多输出稳态统计、FD 零泄漏及 JSON 序列化。 */
void TestRunBenchmarkAndJsonReport() {
    using namespace edgeflow;

    MockBackendSpec spec;
    spec.input_descs = { { "images", { 1, 32, 32, 3 }, DataType::UInt8, TensorFormat::NHWC } };
    spec.output_descs = {
        { "det_head_0", { 1, 84, 8, 8 }, DataType::Float32, TensorFormat::NCHW },
        { "det_head_1", { 1, 84, 4, 4 }, DataType::Float32, TensorFormat::NCHW },
        { "det_head_2", { 1, 84, 2, 2 }, DataType::Float32, TensorFormat::NCHW }
    };
    MockBackend backend(spec);

    std::vector<Tensor> inputs;
    if (!AppendAllocatedTensor(spec.input_descs.front(), inputs)) {
        return;
    }

    BenchmarkOptions opts;
    opts.warmup_runs = 5;
    opts.timed_runs = 50;
    opts.model_path = "virtual/model_\"quoted\".rknn";
    opts.input_source = "synthetic";
    opts.sdk_version = "mock-1.0";
    opts.driver_version = "mock-drv";
    opts.core_mask = "0_1";

    BenchmarkReport report;
    // 1. 未加载后端拦截
    CHECK(!RunBenchmark(backend, inputs, opts, report).ok());

    ModelConfig cfg;
    cfg.model_path = opts.model_path;
    const auto load_st = backend.Load(cfg);
    CHECK(load_st.ok());
    if (!load_st.ok()) {
        return;
    }
    opts.model_sha256 = backend.model_sha256();
    opts.model_load_ms = 1.25;

    // 2. 非法压测参数拦截（timed_runs == 0 或空输入）
    BenchmarkOptions zero_runs = opts;
    zero_runs.timed_runs = 0;
    CHECK(RunBenchmark(backend, inputs, zero_runs, report).code() == ErrorCode::InvalidArgument);
    const std::vector<Tensor> empty_inputs;
    CHECK(RunBenchmark(backend, empty_inputs, opts, report).code() == ErrorCode::InvalidArgument);
    CHECK(backend.run_count() == 0U);

    // 3. 正常执行 warmup(5) + timed(50) = 55 次推理并验证报告指标
    const auto bench_st = RunBenchmark(backend, inputs, opts, report);
    CHECK(bench_st.ok());
    if (!bench_st.ok()) {
        return;
    }
    CHECK(backend.run_count() == 55U);
    CHECK(report.backend_name == "mock");
    CHECK(report.input_descs.size() == 1U);
    CHECK(report.output_descs.size() == 3U);
    CHECK(report.latency.count == 50U);
    CHECK(report.total_wall_ms >= 0.0);
    CHECK(report.wall_throughput_fps >= 0.0);
    CHECK(report.latency.p50_ms >= report.latency.min_ms);
    CHECK(report.latency.p95_ms >= report.latency.p50_ms);
    CHECK(report.latency.p99_ms >= report.latency.p95_ms);
    CHECK(report.latency.max_ms >= report.latency.p99_ms);
    CHECK(report.process_before.vm_rss_kib > 0U);
    CHECK(report.process_after.vm_rss_kib > 0U);
    CHECK(report.process_delta.open_fds_delta == 0);

    // 4. 校验 JSON 序列化输出结构与特殊字符转义
    const std::string json = report.to_json();
    CHECK(json.find("\"warmup_runs\": 5") != std::string::npos);
    CHECK(json.find("\"timed_runs\": 50") != std::string::npos);
    CHECK(json.find("virtual/model_\\\"quoted\\\".rknn") != std::string::npos);
    CHECK(json.find("\"core_mask\": \"0_1\"") != std::string::npos);
    CHECK(json.find("\"det_head_2\"") != std::string::npos);
    CHECK(json.find("\"p99_ms\":") != std::string::npos);
    CHECK(json.find("\"throughput_fps\":") != std::string::npos);
    CHECK(json.find("\"open_fds_delta\": 0,") != std::string::npos);
    CHECK(json.find("\"cpu_user_ms\":") != std::string::npos);
    CHECK(json.find("\"cpu_sys_ms\":") != std::string::npos);
    CHECK(json.find("\"cpu_total_ms\":") != std::string::npos);
    CHECK(json.find("\"cpu_usage_pct\":") != std::string::npos);
    CHECK(json.find("\"npu_load_pct\":") != std::string::npos);
    CHECK(json.find("\"telemetry\":") != std::string::npos);
    CHECK(json.find("\"active\":") != std::string::npos);

    // 5. 预热阶段后端报错应立即中止并透传错误码
    ModelConfig fail_cfg = cfg;
    fail_cfg.backend_options["fail_run"] = "true";
    CHECK(backend.Load(fail_cfg).ok());
    CHECK(RunBenchmark(backend, inputs, opts, report).code() == ErrorCode::RuntimeError);
}

/** 测试 COCO 类别映射、IoU 交并比计算与贪心 NMS（同类别抑制 / 跨类别保留 / 异常拦截）。 */
void TestDetectionIoUAndNms() {
    using namespace edgeflow;

    // 1. COCO 类别名称查询与越界兜底
    CHECK(std::string(CocoClassName(0)) == "person");
    CHECK(std::string(CocoClassName(5)) == "bus");
    CHECK(std::string(CocoClassName(16)) == "dog");
    CHECK(std::string(CocoClassName(79)) == "toothbrush");
    CHECK(std::string(CocoClassName(80)) == "unknown");
    CHECK(std::string(CocoClassName(9999)) == "unknown");

    // 2. ComputeIoU：完全重合、不相交、贴边、精确重叠与零面积退化框
    const Detection box_a{ 0, 0.9f, 0.0f, 0.0f, 10.0f, 10.0f };
    const Detection box_same{ 0, 0.8f, 0.0f, 0.0f, 10.0f, 10.0f };
    const Detection box_disjoint{ 0, 0.8f, 20.0f, 20.0f, 30.0f, 30.0f };
    const Detection box_touch{ 0, 0.8f, 10.0f, 0.0f, 20.0f, 10.0f };
    const Detection box_half{ 0, 0.8f, 5.0f, 0.0f, 15.0f, 10.0f };
    const Detection box_zero{ 0, 0.8f, 5.0f, 5.0f, 5.0f, 5.0f };

    CHECK(std::fabs(ComputeIoU(box_a, box_same) - 1.0f) < 1e-6f);
    CHECK(ComputeIoU(box_a, box_disjoint) == 0.0f);
    CHECK(ComputeIoU(box_a, box_touch) == 0.0f);
    // 交集 5*10=50, 并集 100+100-50=150 -> IoU = 1/3
    CHECK(std::fabs(ComputeIoU(box_a, box_half) - (1.0f / 3.0f)) < 1e-5f);
    CHECK(ComputeIoU(box_a, box_zero) == 0.0f);

    // 3. NonMaxSuppression 参数与非法候选框拦截
    std::vector<Detection> out;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(NonMaxSuppression({}, -0.1f, 10, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({}, 1.1f, 10, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({}, qnan, 10, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({}, inf, 10, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({}, 0.45f, 0, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({ { 0, 0.9f, 20.0f, 0.0f, 10.0f, 10.0f } }, 0.45f, 10, false, out).code() == ErrorCode::InvalidArgument);
    CHECK(NonMaxSuppression({ { 0, qnan, 0.0f, 0.0f, 10.0f, 10.0f } }, 0.45f, 10, false, out).code() == ErrorCode::InvalidArgument);

    // 空候选集正常返回 Ok
    CHECK(NonMaxSuppression({}, 0.45f, 10, false, out).ok());
    CHECK(out.empty());

    // 4. 类别感知 NMS vs 跨类别 NMS + 同分确定性排序 + max_detections 截断
    const std::vector<Detection> candidates = {
        { 5, 0.80f, 0.0f, 0.0f, 100.0f, 100.0f },    // bus, 与 class 0 高度重叠
        { 0, 0.90f, 2.0f, 2.0f, 102.0f, 102.0f },    // person 最高分
        { 0, 0.70f, 5.0f, 5.0f, 105.0f, 105.0f },    // person 冗余框，应被抑制
        { 2, 0.80f, 300.0f, 300.0f, 400.0f, 400.0f } // car, 与 bus 同分 0.80，按 class_id 升序排在 bus 前
    };
    CHECK(NonMaxSuppression(candidates, 0.45f, 10, false, out).ok());
    CHECK(out.size() == 3U);
    if (out.size() == 3U) {
        CHECK(out[0].class_id == 0U && std::fabs(out[0].score - 0.90f) < 1e-6f);
        CHECK(out[1].class_id == 2U && std::fabs(out[1].score - 0.80f) < 1e-6f);
        CHECK(out[2].class_id == 5U && std::fabs(out[2].score - 0.80f) < 1e-6f);
    }

    // class_agnostic == true 时，与最高分 person 重叠的 bus 也会被抑制
    CHECK(NonMaxSuppression(candidates, 0.45f, 10, true, out).ok());
    CHECK(out.size() == 2U);
    if (out.size() == 2U) {
        CHECK(out[0].class_id == 0U);
        CHECK(out[1].class_id == 2U);
    }

    // max_detections 截断
    CHECK(NonMaxSuppression(candidates, 0.45f, 2, false, out).ok());
    CHECK(out.size() == 2U);
}

/** 测试 DecodeYoloV8 的单输出布局、Rockchip 6/9 分支 DFL 解码以及异常输入防御。 */
void TestDecodeYoloV8SingleAndRockchipDfl() {
    using namespace edgeflow;

    DetectionConfig cfg;
    cfg.input_width = 640;
    cfg.input_height = 640;
    cfg.conf_threshold = 0.25f;
    cfg.nms_iou_threshold = 0.45f;
    cfg.max_detections = 100;

    std::vector<Detection> detections;

    // 1. 非法配置与空/未知输出数量拦截
    DetectionConfig bad_cfg = cfg;
    bad_cfg.input_width = 0;
    CHECK(DecodeYoloV8({}, bad_cfg, detections).code() == ErrorCode::InvalidArgument);
    bad_cfg = cfg;
    bad_cfg.conf_threshold = 0.0f;
    CHECK(DecodeYoloV8({}, bad_cfg, detections).code() == ErrorCode::InvalidArgument);
    bad_cfg.conf_threshold = 1.1f;
    CHECK(DecodeYoloV8({}, bad_cfg, detections).code() == ErrorCode::InvalidArgument);
    CHECK(DecodeYoloV8({}, cfg, detections).code() == ErrorCode::InvalidArgument);

    std::vector<Tensor> two_outputs;
    CHECK(AppendAllocatedTensor({ "a", { 1, 10 }, DataType::Float32, TensorFormat::Undefined }, two_outputs));
    CHECK(AppendAllocatedTensor({ "b", { 1, 10 }, DataType::Float32, TensorFormat::Undefined }, two_outputs));
    CHECK(DecodeYoloV8(two_outputs, cfg, detections).code() == ErrorCode::InvalidArgument);

    // 2. 单输出布局异常拦截：非 Float32 / 非 3D / batch != 1 / channels <= 4
    {
        std::vector<Tensor> bad_single;
        CHECK(AppendAllocatedTensor({ "u8", { 1, 84, 4 }, DataType::UInt8, TensorFormat::Undefined }, bad_single));
        CHECK(DecodeYoloV8(bad_single, cfg, detections).code() == ErrorCode::InvalidArgument);

        bad_single.clear();
        CHECK(AppendAllocatedTensor({ "rank2", { 1, 84 }, DataType::Float32, TensorFormat::Undefined }, bad_single));
        CHECK(DecodeYoloV8(bad_single, cfg, detections).code() == ErrorCode::InvalidArgument);

        bad_single.clear();
        CHECK(AppendAllocatedTensor({ "batch2", { 2, 84, 4 }, DataType::Float32, TensorFormat::Undefined }, bad_single));
        CHECK(DecodeYoloV8(bad_single, cfg, detections).code() == ErrorCode::InvalidArgument);

        bad_single.clear();
        CHECK(AppendAllocatedTensor({ "ch4", { 1, 4, 4 }, DataType::Float32, TensorFormat::Undefined }, bad_single));
        CHECK(DecodeYoloV8(bad_single, cfg, detections).code() == ErrorCode::InvalidArgument);
    }

    // 3. 原生单输出 [1, 84, 4] 正常解码 + 边界裁剪 + NMS
    {
        std::vector<Tensor> single_out;
        const std::size_t anchors = 4;
        CHECK(AppendAllocatedTensor({ "output0", { 1, 84, anchors }, DataType::Float32, TensorFormat::Undefined }, single_out));
        auto* data = single_out[0].MutableData<float>();
        CHECK(data != nullptr);
        if (data == nullptr) {
            return;
        }
        auto set_anchor = [&](std::size_t idx, float cx, float cy, float w, float h, std::size_t cls_id, float score) {
            data[0 * anchors + idx] = cx;
            data[1 * anchors + idx] = cy;
            data[2 * anchors + idx] = w;
            data[3 * anchors + idx] = h;
            data[(4 + cls_id) * anchors + idx] = score;
        };
        // anchor 0: person 0.90 -> [150, 200, 250, 400]
        set_anchor(0, 200.0f, 300.0f, 100.0f, 200.0f, 0, 0.90f);
        // anchor 1: person 0.70, 与 anchor 0 高度重叠 -> 应被 NMS 抑制
        set_anchor(1, 205.0f, 300.0f, 100.0f, 200.0f, 0, 0.70f);
        // anchor 2: bus 0.85, 超出右下角 -> 裁剪到 [570, 570, 640, 640]
        set_anchor(2, 620.0f, 620.0f, 100.0f, 100.0f, 5, 0.85f);
        // anchor 3: 低分 0.10 -> 低于阈值被过滤
        set_anchor(3, 100.0f, 100.0f, 50.0f, 50.0f, 2, 0.10f);

        const Status st = DecodeYoloV8(single_out, cfg, detections);
        CHECK(st.ok());
        CHECK(detections.size() == 2U);
        if (detections.size() == 2U) {
            CHECK(detections[0].class_id == 0U);
            CHECK(std::fabs(detections[0].score - 0.90f) < 1e-6f);
            CHECK(std::fabs(detections[0].x1 - 150.0f) < 1e-3f);
            CHECK(std::fabs(detections[0].y1 - 200.0f) < 1e-3f);
            CHECK(std::fabs(detections[0].x2 - 250.0f) < 1e-3f);
            CHECK(std::fabs(detections[0].y2 - 400.0f) < 1e-3f);

            CHECK(detections[1].class_id == 5U);
            CHECK(std::fabs(detections[1].score - 0.85f) < 1e-6f);
            CHECK(std::fabs(detections[1].x1 - 570.0f) < 1e-3f);
            CHECK(std::fabs(detections[1].y1 - 570.0f) < 1e-3f);
            CHECK(std::fabs(detections[1].x2 - 640.0f) < 1e-3f);
            CHECK(std::fabs(detections[1].y2 - 640.0f) < 1e-3f);
        }
    }

    // 4. Rockchip 9 分支与 6 分支 DFL 解码 + score_sum 剪枝 + 异常形状防御
    {
        auto build_rockchip_outputs = [&](bool include_sum, std::vector<Tensor>& outs) -> bool {
            outs.clear();
            const std::uint32_t grids[3] = { 8, 4, 2 }; // 对应 640x640 下 stride = 80, 160, 320
            for (std::size_t s = 0; s < 3; ++s) {
                const std::uint32_t g = grids[s];
                if (!AppendAllocatedTensor({ "box", { 1, 64, g, g }, DataType::Float32, TensorFormat::NCHW }, outs)) {
                    return false;
                }
                if (!AppendAllocatedTensor({ "cls", { 1, 80, g, g }, DataType::Float32, TensorFormat::NCHW }, outs)) {
                    return false;
                }
                if (include_sum) {
                    if (!AppendAllocatedTensor({ "sum", { 1, 1, g, g }, DataType::Float32, TensorFormat::NCHW }, outs)) {
                        return false;
                    }
                }
            }
            // 在尺度 0 (8x8, stride=80) 写入两个网格点：
            // 点 A: (x=3, y=2), bus (id=5), score=0.88, score_sum=0.90, DFL 四边 bin=[1, 2, 1, 2]
            //       期望像素坐标: [(3.5-1)*80, (2.5-2)*80, (3.5+1)*80, (2.5+2)*80] = [200, 40, 360, 360]
            const std::size_t hw0 = 8U * 8U;
            auto* box0 = outs[0].MutableData<float>();
            auto* cls0 = outs[1].MutableData<float>();
            float* sum0 = include_sum ? outs[2].MutableData<float>() : nullptr;
            if (box0 == nullptr || cls0 == nullptr || (include_sum && sum0 == nullptr)) {
                return false;
            }
            const std::size_t idx_a = 2U * 8U + 3U;
            cls0[5U * hw0 + idx_a] = 0.88f;
            if (sum0 != nullptr) {
                sum0[idx_a] = 0.90f;
            }
            const std::size_t target_bins[4] = { 1, 2, 1, 2 };
            for (std::size_t side = 0; side < 4; ++side) {
                box0[(side * 16U + target_bins[side]) * hw0 + idx_a] = 20.0f;
            }
            // 点 B: (x=1, y=1), person (id=0), cls=0.95 但故意设置 score_sum=0.05 (< 0.25)
            //       9 分支下会被 score_sum 快速跳过；6 分支下无 score_sum 则会被正常检出
            const std::size_t idx_b = 1U * 8U + 1U;
            cls0[0U * hw0 + idx_b] = 0.95f;
            if (sum0 != nullptr) {
                sum0[idx_b] = 0.05f;
            }
            for (std::size_t side = 0; side < 4; ++side) {
                box0[(side * 16U + 1U) * hw0 + idx_b] = 20.0f;
            }
            return true;
        };

        // 4.1 9 分支验证：只检出点 A（点 B 被 score_sum 剪枝）
        std::vector<Tensor> outs9;
        CHECK(build_rockchip_outputs(true, outs9));
        CHECK(DecodeYoloV8(outs9, cfg, detections).ok());
        CHECK(detections.size() == 1U);
        if (detections.size() == 1U) {
            CHECK(detections[0].class_id == 5U);
            CHECK(std::fabs(detections[0].score - 0.88f) < 1e-6f);
            CHECK(std::fabs(detections[0].x1 - 200.0f) < 1e-2f);
            CHECK(std::fabs(detections[0].y1 - 40.0f) < 1e-2f);
            CHECK(std::fabs(detections[0].x2 - 360.0f) < 1e-2f);
            CHECK(std::fabs(detections[0].y2 - 360.0f) < 1e-2f);
        }

        // 4.2 6 分支验证：无 score_sum，点 A 与点 B 均被检出，按分数降序
        std::vector<Tensor> outs6;
        CHECK(build_rockchip_outputs(false, outs6));
        CHECK(DecodeYoloV8(outs6, cfg, detections).ok());
        CHECK(detections.size() == 2U);
        if (detections.size() == 2U) {
            CHECK(detections[0].class_id == 0U && std::fabs(detections[0].score - 0.95f) < 1e-6f);
            CHECK(detections[1].class_id == 5U && std::fabs(detections[1].score - 0.88f) < 1e-6f);
        }

        // 4.3 9 分支异常防御：篡改 sum_t 维度为 [1, 1, 2, 2] 应拦截而非越界
        Tensor bad_sum;
        CHECK(Tensor::Allocate({ "bad_sum", { 1, 1, 2, 2 }, DataType::Float32, TensorFormat::NCHW }, bad_sum).ok());
        outs9[2] = std::move(bad_sum);
        CHECK(DecodeYoloV8(outs9, cfg, detections).code() == ErrorCode::InvalidArgument);

        // 4.4 6 分支异常防御：非 Float32 类型张量应返回 InvalidArgument 而非空指针崩溃
        Tensor bad_u8_box;
        CHECK(Tensor::Allocate({ "u8_box", { 1, 64, 8, 8 }, DataType::UInt8, TensorFormat::NCHW }, bad_u8_box).ok());
        outs6[0] = std::move(bad_u8_box);
        CHECK(DecodeYoloV8(outs6, cfg, detections).code() == ErrorCode::InvalidArgument);
    }
}

/** 测试原生仿射 Int8 YOLOv8 6/9 分支解码（负原始分数、精确边界阈值、全拒绝哨兵与非法量化参数拦截）。 */
void TestDecodeYoloV8NativeInt8() {
    using namespace edgeflow;

    for (bool with_sum : { false, true }) {
        std::vector<Tensor> q;
        std::vector<Tensor> f;
        auto add = [&](std::uint32_t channels, int zp, float scale, int val) {
            TensorDesc d{
                "branch",
                { 1, channels, 1, 1 },
                DataType::Int8,
                TensorFormat::NCHW,
                { QuantType::Affine, zp, scale, 0 }
            };
            CHECK(Tensor::Allocate(d, q.emplace_back()).ok());
            d.dtype = DataType::Float32;
            d.quant = {};
            CHECK(Tensor::Allocate(d, f.emplace_back()).ok());
            std::fill_n(q.back().MutableData<std::int8_t>(), channels, static_cast<std::int8_t>(val));
            std::fill_n(f.back().MutableData<float>(), channels, (val - zp) * scale);
        };
        for (int scale = 0; scale < 3; ++scale) {
            add(64, 0, 1.0f, -12);
            for (int side = 0; side < 4; ++side) {
                q.back().MutableData<std::int8_t>()[16 * side] = 0;
                f.back().MutableData<float>()[16 * side] = 0.0f;
            }
            add(80, -120, 1.0f / 256.0f, -120);
            if (scale == 0) {
                // (-56 - (-120)) / 256 == 0.25, 测试原始值为负且恰好等于阈值时仍被保留
                q.back().MutableData<std::int8_t>()[17] = -56;
                f.back().MutableData<float>()[17] = 0.25f;
            }
            if (with_sum) {
                add(1, -10, 1.0f / 32.0f, -2);
            }
        }
        std::vector<Detection> actual;
        std::vector<Detection> expected;
        DetectionConfig cfg;
        CHECK(DecodeYoloV8(f, cfg, expected).ok() && expected.size() == 1U);
        CHECK(DecodeYoloV8(q, cfg, actual).ok() && actual.size() == 1U);
        if (expected.empty() || actual.empty()) {
            continue;
        }
        const auto first = actual.front();
        CHECK(first.class_id == 17U && first.score == 0.25f);
        CHECK(std::fabs(first.x1 - expected[0].x1) < 1e-5f && std::fabs(first.y2 - expected[0].y2) < 1e-5f);

        // 略高于 0.25 必须被滤除
        cfg.conf_threshold = std::nextafter(0.25f, 1.0f);
        CHECK(DecodeYoloV8(q, cfg, actual).ok() && actual.empty());

        cfg.conf_threshold = 0.25f;
        if (with_sum) {
            q[2].MutableData<std::int8_t>()[0] = -3;
            CHECK(DecodeYoloV8(q, cfg, actual).ok() && actual.empty());
            q[2].MutableData<std::int8_t>()[0] = 127;
        }

        // 127 也达不到 1.0f，阈值哨兵 128 不得截断为 int8_t
        q[1].MutableData<std::int8_t>()[17] = 127;
        cfg.conf_threshold = 1.0f;
        CHECK(DecodeYoloV8(q, cfg, actual).ok() && actual.empty());

        // 非法 scale 与混合类型必须拦截
        auto bad = q[1].Desc();
        bad.quant.scale = 0.0f;
        CHECK(Tensor::Allocate(bad, q[1]).ok());
        CHECK(!DecodeYoloV8(q, cfg, actual).ok());
        q[1] = std::move(f[1]);
        CHECK(!DecodeYoloV8(q, cfg, actual).ok());
    }
}

/** 测试外部 DMA-BUF Tensor 生命周期/校验、CPU 与 Mock 拒绝写入/读取 DMA，以及 HalfToFloat/ReadScores 转换。 */
void TestExternalDmaTensorAndOutputValues() {
    using namespace edgeflow;

    ScopedTempFile tmp("tensor_owner", std::vector<std::uint8_t>(64));
    const int fd = ::open(tmp.path().c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    TensorDesc d{ "input", { 1, 2, 2, 3 }, DataType::UInt8, TensorFormat::NHWC };
    std::shared_ptr<void> owner = std::make_shared<int>(123);
    std::weak_ptr<void> weak = owner;
    Tensor t;
    CHECK(!Tensor::FromExternalDmaBuf(d, -1, nullptr, 12, owner, t).ok());
    CHECK(!Tensor::FromExternalDmaBuf(d, fd, nullptr, 11, owner, t).ok());
    CHECK(!Tensor::FromExternalDmaBuf(d, fd, nullptr, 65, owner, t).ok());
    CHECK(!Tensor::FromExternalDmaBuf(d, fd, nullptr, 12, {}, t).ok());
    CHECK(Tensor::FromExternalDmaBuf(d, fd, nullptr, 64, owner, t).ok());
    owner.reset();
    CHECK(!weak.expired() && t.Validate().ok() && t.SizeBytes() == 12U);
    CHECK(!t.RawData() && !t.MutableData<std::uint8_t>() && CanReuseOutput(t, d));

    Tensor moved(std::move(t));
    CHECK(!t.Validate().ok() && t.DmaFd() == -1 && moved.DmaFd() == fd);

    // CPU 预处理器不得静默替换或未同步写入 DMA 目标
    Frame img;
    CHECK(Frame::AllocateHost({ 2, 2, PixelFormat::RGB888 }, img).ok());
    PreprocessConfig cfg;
    cfg.dst_width = 2;
    cfg.dst_height = 2;
    cfg.output_name = d.name;
    CHECK(CpuPreprocessor().Run(img, cfg, moved).code() == ErrorCode::Unsupported);
    CHECK(moved.DmaFd() == fd);

    // MockBackend 仅允许 Host 输入，必须拦截 DMA 输入
    {
        MockBackendSpec spec;
        spec.input_descs = { d };
        MockBackend mock(spec);
        ModelConfig mcfg;
        mcfg.model_path = "virtual.rknn";
        CHECK(mock.Load(mcfg).ok());
        std::vector<Tensor> dma_in;
        dma_in.push_back(std::move(moved));
        std::vector<Tensor> mock_out;
        CHECK(mock.Run(dma_in, mock_out).code() == ErrorCode::Unsupported);
        moved = std::move(dma_in.front());
    }

    moved = Tensor{};
    CHECK(weak.expired() && ::fcntl(fd, F_GETFD) >= 0);
    (void)::close(fd);

    // HalfToFloat & ReadScores 转换校验
    CHECK(HalfToFloat({ 0x3c00 }) == 1.0f && HalfToFloat({ 0xbc00 }) == -1.0f);
    CHECK(HalfToFloat({ 1 }) == std::ldexp(1.0f, -24));
    CHECK(std::isinf(HalfToFloat({ 0x7c00 })) && std::isnan(HalfToFloat({ 0x7e00 })));
    CHECK(std::signbit(HalfToFloat({ 0x8000 })));

    Tensor u;
    d.quant = { QuantType::Affine, 128, 0.25f, 0 };
    CHECK(Tensor::Allocate(d, u).ok());
    std::vector<float> values;
    CHECK(ReadScores(u, values, 1).ok() && values.size() == 1U && values[0] == -32.0f);
}

} // namespace

/**
 * 单元测试入口, 运行所有核心离线测试并按结果返回退出码
 */
int main() {
    TestStatus();
    TestSystemProbeModelChecks();
    TestSystemReportToJson();
    TestLoadJpegRgb24();
    TestTopKPredictions();
    TestComputeLatencyStats();
    TestTensorDescAndAllocation();
    TestMockBackendLifecycleAndErrorPaths();
    TestMockBackendFaultInjectionAndStrongGuarantee();
    TestMockBackendMultiOutputPolymorphism();
    TestSha256AndFileVerification();
    TestProcessProbeAndFdLeakDetection();
    TestRunBenchmarkAndJsonReport();
    TestDetectionIoUAndNms();
    TestDecodeYoloV8SingleAndRockchipDfl();
    TestDecodeYoloV8NativeInt8();
    TestExternalDmaTensorAndOutputValues();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_unit_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
}

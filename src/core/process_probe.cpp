#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <sys/resource.h>
#include <system_error>

namespace edgeflow {
namespace {

/**
 * RAII 目录句柄守卫, 确保调用 closedir 释放采样器自身占用的 dirfd
 */
class DirCloser {
public:
    explicit DirCloser(DIR* dir) noexcept
        : dir_(dir) {}
    ~DirCloser() noexcept {
        if (dir_ != nullptr) {
            (void)::closedir(dir_);
        }
    }
    DirCloser(const DirCloser&) = delete;
    DirCloser& operator=(const DirCloser&) = delete;

private:
    DIR* dir_ = nullptr;
};

/**
 * 文件名称解析为非负整数
 */
bool ParseFdNumber(std::string_view name, int& out_fd) noexcept {
    if (name.empty() || (name.size() > 1 && name[0] == '0')) {
        return false;
    }
    int value = -1;
    const auto result = std::from_chars(name.begin(), name.end(), value);
    if (result.ec != std::errc{} || result.ptr != name.end() || value < 0) {
        return false;
    }
    out_fd = value;
    return true;
}

/**
 * 从 /proc/self/status 格式文件中解析 VmRSS 与 VmHWM, 单位 KiB
 */
Status ReadProcessMemory(const std::string& status_path, std::uint64_t& out_vm_rss_kib, std::uint64_t& out_vm_hwm_kib) {
    std::ifstream in(status_path);
    if (!in) {
        return Status::IoError("cannot open process status file: " + status_path);
    }
    std::optional<std::uint64_t> vm_rss_kib;
    std::optional<std::uint64_t> vm_hwm_kib;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key;
        std::string value_str;
        std::string unit;
        std::string extra;
        if (!(row >> key >> value_str)) {
            continue;
        }
        if (key != "VmRSS:" && key != "VmHWM:") {
            continue;
        }
        if (!(row >> unit) || row >> extra || unit != "kB") {
            return Status::IoError("invalid format or unit for " + key + " in '" + status_path + "'");
        }
        std::uint64_t parsed = 0;
        const auto result = std::from_chars(value_str.data(), value_str.data() + value_str.size(), parsed);
        if (result.ec != std::errc{} || result.ptr != value_str.data() + value_str.size()) {
            return Status::IoError("invalid integer value for " + key + " in '" + status_path + "'");
        }
        if (key == "VmRSS:") {
            vm_rss_kib = parsed;
        } else {
            vm_hwm_kib = parsed;
        }
        if (vm_hwm_kib && vm_rss_kib) {
            break;
        }
    }
    if (in.bad()) {
        return Status::IoError("error while reading process status file: " + status_path);
    }
    if (!vm_rss_kib || !vm_hwm_kib) {
        return Status::IoError("missing VmRSS or VmHWM in process status file: " + status_path);
    }
    out_vm_rss_kib = *vm_rss_kib;
    out_vm_hwm_kib = *vm_hwm_kib;
    return Status::Ok();
}

/**
 * 统计 fd 目录中的打开句柄数
 * 采样真实 /proc/self/fd 时要扣除 opendir 自身占用的 dirfd
 */
Status CountOpenFds(const std::string& fd_dir_path, std::size_t& out_open_fds) {
    DIR* dir = ::opendir(fd_dir_path.c_str());
    if (dir == nullptr) {
        const int err = errno;
        return Status::IoError("cannot open fd directory '" + fd_dir_path + "': " + std::strerror(err));
    }
    DirCloser guard(dir);
    const int self_dir_fd = ::dirfd(dir);
    if (self_dir_fd < 0) {
        const int err = errno;
        return Status::IoError("dirfd failed for '" + fd_dir_path + "': " + std::strerror(err));
    }
    // 仅当采样当前进程真实的 /proc/self/fd 时扣除采样器自身的 dirfd
    const bool is_self_fd_dir = (fd_dir_path == "/proc/self/fd" || fd_dir_path == "/proc/self/fd/");
    std::size_t count = 0;
    while (true) {
        errno = 0;
        const dirent* entry = ::readdir(dir);
        if (entry == nullptr) {
            if (errno != 0) {
                const int err = errno;
                return Status::IoError("error reading fd directory '" + fd_dir_path + "': " + std::strerror(err));
            }
            break;
        }
        const std::string_view name(entry->d_name);
        if (name == "." || name == "..") {
            continue;
        }
        int fd_num = -1;
        if (!ParseFdNumber(name, fd_num)) {
            continue;
        }
        if (is_self_fd_dir && fd_num == self_dir_fd) {
            continue;
        }
        ++count;
    }
    out_open_fds = count;
    return Status::Ok();
}

/**
 * 两个 uint64_t 之间的有符号差值 (after - before)
 */
constexpr std::int64_t SaturatedSignedDiff(std::uint64_t before, std::uint64_t after) noexcept {
    constexpr std::uint64_t kMaxInt64 = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (after >= before) {
        const std::uint64_t diff = after - before;
        return diff > kMaxInt64 ? std::numeric_limits<std::int64_t>::max()
                                : static_cast<std::int64_t>(diff);
    }
    const std::uint64_t diff = before - after;
    if (diff > kMaxInt64) {
        return std::numeric_limits<std::int64_t>::min();
    }
    return -static_cast<std::int64_t>(diff);
}

double TimevalToMs(const timeval& tv) noexcept {
    return static_cast<double>(tv.tv_sec) * 1000.0 + static_cast<double>(tv.tv_usec) / 1000.0;
}

Status ReadSelfCpuTimeMs(double& out_user_ms, double& out_sys_ms) {
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0) {
        const int err = errno;
        return Status::IoError(std::string("getrusage(RUSAGE_SELF) failed: ") + std::strerror(err));
    }
    out_user_ms = TimevalToMs(usage.ru_utime);
    out_sys_ms = TimevalToMs(usage.ru_stime);
    return Status::Ok();
}

} // namespace

Status ProcessProbe::CollectSelf(ProcessSample& out) {
    ProcessSample sample;
    Status status = CollectFromPaths("/proc/self/status", "/proc/self/fd", sample);
    if (!status.ok()) {
        return status;
    }
    status = ReadSelfCpuTimeMs(sample.cpu_user_ms, sample.cpu_sys_ms);
    if (!status.ok()) {
        return status;
    }
    out = sample;
    return Status::Ok();
}

Status ProcessProbe::CollectFromPaths(const std::string& status_path, const std::string& fd_dir_path, ProcessSample& out) {
    if (status_path.empty()) {
        return Status::InvalidArgument("ProcessProbe: status_path must not be empty");
    }
    if (fd_dir_path.empty()) {
        return Status::InvalidArgument("ProcessProbe: fd_dir_path must not be empty");
    }
    try {
        ProcessSample sample;
        Status status = ReadProcessMemory(status_path, sample.vm_rss_kib, sample.vm_hwm_kib);
        if (!status.ok()) {
            return status;
        }
        status = CountOpenFds(fd_dir_path, sample.open_fds);
        if (!status.ok()) {
            return status;
        }
        out = sample;
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

ProcessDelta ProcessProbe::ComputeDelta(const ProcessSample& before, const ProcessSample& after, double total_wall_ms) noexcept {
    ProcessDelta delta;
    delta.vm_rss_delta_kib = SaturatedSignedDiff(before.vm_rss_kib, after.vm_rss_kib);
    delta.peak_vm_hwm_kib = std::max(before.vm_hwm_kib, after.vm_hwm_kib);
    delta.open_fds_delta = SaturatedSignedDiff(
        static_cast<std::uint64_t>(before.open_fds),
        static_cast<std::uint64_t>(after.open_fds)
    );
    delta.cpu_user_ms = std::max(0.0, after.cpu_user_ms - before.cpu_user_ms);
    delta.cpu_sys_ms = std::max(0.0, after.cpu_sys_ms - before.cpu_sys_ms);
    delta.cpu_total_ms = delta.cpu_user_ms + delta.cpu_sys_ms;
    delta.cpu_usage_pct = (std::isfinite(total_wall_ms) && total_wall_ms > 0.0)
                              ? (delta.cpu_total_ms / total_wall_ms) * 100.0
                              : 0.0;
    return delta;
}

} // namespace edgeflow
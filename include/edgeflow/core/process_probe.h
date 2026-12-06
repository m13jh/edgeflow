#pragma once

#include "edgeflow/core/status.h"
#include <cstdint>

namespace edgeflow {

/**
 * 单次进程资源快照
 */
struct ProcessSample {
    std::uint64_t vm_rss_kib = 0; // 当前驻留物理内存大小
    std::uint64_t vm_hwm_kib = 0; // 进程启动以来历史峰值物理内存
    std::size_t open_fds = 0;     // 当前打开的文件描述符数量
    // CPU 使用率
    double cpu_user_ms = 0.0; // 进程累计用户态 CPU 时间
    double cpu_sys_ms = 0.0;  // 进程累计内核态 CPU 时间
};

/**
 * 压测前后进程资源变化量, 供 bench rknn 输出标准 JSON 报告
 */
struct ProcessDelta {
    // 必须使用有符号 int64_t: OS 页回收可能使压测后 RSS 略小于压测前, 无符号相减会下溢成超大整数
    std::int64_t vm_rss_delta_kib = 0; // 物理内存变化量
    std::uint64_t peak_vm_hwm_kib = 0; // 峰值物理内存
    std::int64_t open_fds_delta = 0;   // 打开的文件描述符数量变化量
    // CPU 使用率
    double cpu_user_ms = 0.0;   // 压测期间用户态 CPU 耗时
    double cpu_sys_ms = 0.0;    // 压测期间内核态 CPU 耗时
    double cpu_total_ms = 0.0;  // 压测期间总 CPU 耗时
    double cpu_usage_pct = 0.0; // (cpu_total_ms / total_wall_ms) * 100.0 (多线程可超过 100%)
};

class ProcessProbe {
public:
    // 采集当前进程 /proc/self 的物理内存与打开句柄快照
    static Status CollectSelf(ProcessSample& out);
    // 从指定的 status 文件与 fd 目录采集快照, 供单元测试注入伪造路径
    static Status CollectFromPaths(const std::string& status_path, const std::string& fd_dir_path, ProcessSample& out);
    // 计算压测前后的有符号差值与历史最高内存水位
    static ProcessDelta ComputeDelta(const ProcessSample& before, const ProcessSample& after, double total_wall_ms = 0.0) noexcept;
};

} // namespace edgeflow
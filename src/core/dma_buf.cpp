#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/scoped_fd.h"
#include "edgeflow/core/status.h"
#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <new>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <system_error>
#include <utility>

namespace edgeflow {
namespace {

Status SyscallError(const char* operation, int error, bool opening_heap = false) {
    if (error == ENOMEM) {
        return Status::RuntimeError("out of memory");
    }
    try {
        std::string msg = std::string(operation) + ": " + std::system_category().message(error);
        if (opening_heap) {
            if (error == ENOENT || error == ENODEV) {
                return Status::NotFound(std::move(msg));
            }
            if (error == EACCES || error == EPERM) {
                return Status::PermissionDenied(std::move(msg));
            }
        }
        return Status::IoError(std::move(msg));
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

// CPU 和 NPU 的数据同步
Status SyncImpl(const DmaBuf& buf, DmaBufSyncMode mode, bool start) {
    if (!buf.Valid()) {
        return Status::RuntimeError("DMA-BUF is not initialized");
    }
    dma_buf_sync req{};
    switch (mode) {
    case DmaBufSyncMode::Read:
        req.flags = DMA_BUF_SYNC_READ;
        break;
    case DmaBufSyncMode::Write:
        req.flags = DMA_BUF_SYNC_WRITE;
        break;
    case DmaBufSyncMode::ReadWrite:
        req.flags = DMA_BUF_SYNC_RW;
        break;
    default:
        return Status::InvalidArgument("invalid DMA-BUF sync mode");
    }
    // 同步开始或结束
    req.flags |= start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END;
    int ret;
    do {
        ret = ::ioctl(buf.Fd(), DMA_BUF_IOCTL_SYNC, &req);
        // CPU 访问同步 ioctl 遇到这两种错误时进行重试
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    if (ret == -1) {
        const int error = errno;
        return SyscallError("DMA_BUF_IOCTL_SYNC", error);
    }
    return Status::Ok();
}

} // namespace

// 打开 DMA Heap 设备
// 获取了一个可以向内核申请内存的设备句柄
Status DmaBufAllocator::Open(DmaBufAllocator& out, const std::string& heap_path) {
    if (heap_path.empty()) {
        return Status::InvalidArgument("DMA heap path is empty");
    }
    int raw_fd;
    // TODO 读取设备节点会触发调用内核 open 函数, 可能会被中断, 普通文件不需要
    do {
        raw_fd = ::open(heap_path.c_str(), O_RDWR | O_CLOEXEC);
    } while (raw_fd == -1 && errno == EINTR);
    if (raw_fd == -1) {
        const int error = errno;
        // 按照任务要求, Open 的其他错误返回 IoError
        if (error == ENOMEM) {
            return Status::IoError("out of memory");
        }
        return SyscallError("open DMA heap", error, true);
    }
    DmaBufAllocator tmp;
    tmp.heap_fd_.Reset(raw_fd);
    try {
        tmp.heap_path_ = heap_path;
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
    out = std::move(tmp);
    return Status::Ok();
}

// 分配 DMA-BUF
Status DmaBufAllocator::Allocate(std::size_t size_bytes, DmaBuf& out, bool map_immediately) const {
    // 1. 检查分配器是否初始化和数据大小
    if (!IsOpen()) {
        return Status::RuntimeError("DMA heap is not open");
    }
    if (size_bytes == 0) {
        return Status::InvalidArgument("DMA-BUF size must be positive");
    }
    // 2. 构造内核分配请求
    dma_heap_allocation_data req{};
    req.len = size_bytes;
    req.fd_flags = O_RDWR | O_CLOEXEC;
    req.heap_flags = 0;
    // 3. 向内核申请 DMA-BUF
    int ret;
    do {
        ret = ::ioctl(heap_fd_.Get(), DMA_HEAP_IOCTL_ALLOC, &req);
    } while (ret == -1 && errno == EINTR);
    if (ret == -1) {
        const int error = errno;
        return SyscallError("DMA_HEAP_IOCTL_ALLOC", error);
    }
    // 4. 第一时间接管内核返回的 FD
    ScopedFd fd(static_cast<int>(req.fd));
    DmaBuf tmp(std::move(fd), size_bytes);
    // 5. 根据配置决定是否建立 CPU 虚拟地址映射
    if (map_immediately) {
        Status status = tmp.Map();
        if (!status.ok()) {
            return status;
        }
    }
    out = std::move(tmp);
    return Status::Ok();
}

// DMA-BUF 映射到当前进程的虚拟地址空间
Status DmaBuf::Map() {
    if (!Valid()) {
        return Status::RuntimeError("DMA-BUF is not initialized");
    }
    // 重复调用 Map 不会重复映射
    if (IsMapped()) {
        return Status::Ok();
    }
    // nullptr: 由内核选择虚拟地址, MAP_SHARED: 建立共享映射, 而非私有写时复制映射
    void* addr = ::mmap(nullptr, size_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_.Get(), 0);
    if (addr == MAP_FAILED) {
        const int error = errno;
        return SyscallError("mmap DMA-BUF", error);
    }
    if (addr == nullptr) {
        (void)::munmap(addr, size_bytes_);
        return Status::IoError("mmap returned a null address");
    }
    mapped_ = addr;
    return Status::Ok();
}

// 只解除虚拟地址映射, 不会关闭 DMA-BUF FD
void DmaBuf::Unmap() noexcept {
    if (IsMapped()) {
        (void)::munmap(mapped_, size_bytes_);
        mapped_ = nullptr;
    }
}

void DmaBuf::Reset() noexcept {
    Unmap();
    fd_.Reset();
    size_bytes_ = 0;
}

Status DmaBuf::SyncStart(DmaBufSyncMode mode) const {
    return SyncImpl(*this, mode, true);
}

Status DmaBuf::SyncEnd(DmaBufSyncMode mode) const {
    return SyncImpl(*this, mode, false);
}

Status ScopedDmaBufSync::Begin(const DmaBuf& buf, DmaBufSyncMode mode, ScopedDmaBufSync& out) {
    if (out.buf_ != nullptr) {
        return Status::InvalidArgument("sync guard is already active");
    }
    Status status = buf.SyncStart(mode);
    if (!status.ok()) {
        return status;
    }
    out.buf_ = &buf;
    out.mode_ = mode;
    return Status::Ok();
}

Status ScopedDmaBufSync::End() {
    if (buf_ == nullptr) {
        return Status::Ok();
    }
    Status status = buf_->SyncEnd(mode_);
    if (status.ok()) {
        buf_ = nullptr;
    }
    // 失败保留活动状态, 允许显式重试或析构时尽力清理
    return status;
}

void DmaBufAllocator::Reset() noexcept {
    heap_fd_.Reset();
    heap_path_.clear();
}

} // namespace edgeflow
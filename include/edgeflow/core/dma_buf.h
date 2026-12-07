// file: include/edgeflow/core/dma_buf.h
// 封装 /dev/dma_heap/system 分配, mmap/munmap 和 DMA_BUF_IOCTL_SYNC

#pragma once

#include "edgeflow/core/scoped_fd.h"
#include "edgeflow/core/status.h"
#include <cstddef>
#include <utility>

namespace edgeflow {

enum class DmaBufSyncMode {
    Read = 0,  // DMA_BUF_SYNC_READ
    Write,     // WRITE
    ReadWrite, // RW
};

class DmaBufAllocator;

/**
 * 管理一块 DMA-BUF 的生命周期
 */
class DmaBuf {
public:
    DmaBuf() noexcept = default;
    ~DmaBuf() noexcept {
        Reset();
    }

    DmaBuf(const DmaBuf&) = delete;
    DmaBuf& operator=(const DmaBuf&) = delete;
    DmaBuf(DmaBuf&& other) noexcept
        : fd_(std::move(other.fd_)),
          mapped_(std::exchange(other.mapped_, nullptr)),
          size_bytes_(std::exchange(other.size_bytes_, 0)) {}
    DmaBuf& operator=(DmaBuf&& other) noexcept {
        if (this != &other) {
            Reset();
            fd_ = std::move(other.fd_);
            mapped_ = std::exchange(other.mapped_, nullptr);
            size_bytes_ = std::exchange(other.size_bytes_, 0);
        }
        return *this;
    }

    bool Valid() const noexcept {
        return fd_.Valid();
    }
    int Fd() const noexcept {
        return fd_.Get();
    }
    std::size_t SizeBytes() const noexcept {
        return size_bytes_;
    }
    bool IsMapped() const noexcept {
        return mapped_ != nullptr;
    }
    void* Data() noexcept {
        return mapped_;
    }
    const void* Data() const noexcept {
        return mapped_;
    }
    Status Map();
    void Unmap() noexcept;
    Status SyncStart(DmaBufSyncMode mode) const;
    Status SyncEnd(DmaBufSyncMode mode) const;
    void Reset() noexcept;

private:
    friend class DmaBufAllocator; // 只有 DmaBufAllocator 可以调用私有构造函数
    DmaBuf(ScopedFd fd, std::size_t size_bytes) noexcept
        : fd_(std::move(fd)), size_bytes_(size_bytes) {}
    ScopedFd fd_;                // 内存 FD
    void* mapped_ = nullptr;     // 虚拟地址
    std::size_t size_bytes_ = 0; // 内存长度
};

/**
 * 非 owning guard, 活动期间 buf 必须存活, 且不能移动, Reset 或 Unmap
 */
class ScopedDmaBufSync {
public:
    ScopedDmaBufSync() noexcept = default;
    ~ScopedDmaBufSync() noexcept {
        EndNoThrow();
    }

    ScopedDmaBufSync(const ScopedDmaBufSync&) = delete;
    ScopedDmaBufSync& operator=(const ScopedDmaBufSync&) = delete;
    ScopedDmaBufSync(ScopedDmaBufSync&& other) noexcept
        : buf_(std::exchange(other.buf_, nullptr)), mode_(other.mode_) {}
    ScopedDmaBufSync& operator=(ScopedDmaBufSync&& other) noexcept {
        if (this != &other) {
            EndNoThrow();
            buf_ = std::exchange(other.buf_, nullptr);
            mode_ = other.mode_;
        }
        return *this;
    }

    static Status Begin(const DmaBuf& buf, DmaBufSyncMode mode, ScopedDmaBufSync& out);
    Status End();

private:
    void EndNoThrow() noexcept {
        try {
            (void)End();
        } catch (...) {
            // noexcept 析构与移动赋值只做 best-effort 清理。
        }
    }

    const DmaBuf* buf_ = nullptr;
    DmaBufSyncMode mode_ = DmaBufSyncMode::Read;
};

class DmaBufAllocator {
public:
    static constexpr const char* kDefaultHeapPath = "/dev/dma_heap/system";

    DmaBufAllocator() noexcept = default;
    ~DmaBufAllocator() noexcept = default;

    DmaBufAllocator(const DmaBufAllocator&) = delete;
    DmaBufAllocator& operator=(const DmaBufAllocator&) = delete;
    DmaBufAllocator(DmaBufAllocator&& other) noexcept
        : heap_fd_(std::move(other.heap_fd_)), heap_path_(std::move(other.heap_path_)) {
        other.heap_path_.clear();
    }
    DmaBufAllocator& operator=(DmaBufAllocator&& other) noexcept {
        if (this != &other) {
            Reset();
            heap_fd_ = std::move(other.heap_fd_);
            heap_path_ = std::move(other.heap_path_);
            other.heap_path_.clear();
        }
        return *this;
    }

    // 打开 DMA Heap 设备
    static Status Open(DmaBufAllocator& out, const std::string& heap_path = kDefaultHeapPath);
    bool IsOpen() const noexcept {
        return heap_fd_.Valid();
    }
    const std::string& HeapPath() const noexcept {
        return heap_path_;
    }
    void Reset() noexcept;
    // 分配 DMA-BUF
    Status Allocate(std::size_t size_bytes, DmaBuf& out, bool map_immediately = false) const;

private:
    ScopedFd heap_fd_;
    std::string heap_path_;
};

} // namespace edgeflow
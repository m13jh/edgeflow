// file: include/edgeflow/core/scoped_fd.h
// 管理单个 POSIX 文件描述符, 禁拷贝可移动, 析构自动关闭

#pragma once

#include <unistd.h>
#include <utility>

namespace edgeflow {

class ScopedFd {
public:
    ScopedFd() noexcept = default;
    explicit ScopedFd(int fd) noexcept
        : fd_(fd < 0 ? -1 : fd) {}
    ~ScopedFd() noexcept {
        Reset();
    }
    // 禁拷贝
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    // 可移动
    ScopedFd(ScopedFd&& other) noexcept
        : fd_(std::exchange(other.fd_, -1)) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (&other == this) {
            return *this;
        }
        Reset(other.Release());
        return *this;
    }
    // 获取文件描述符
    int Get() const noexcept {
        return fd_;
    }
    // 释放文件描述符, 不自动关闭
    int Release() noexcept {
        return std::exchange(fd_, -1);
    }
    // 关闭旧文件描述符, 并接管新文件描述符
    void Reset(int new_fd = -1) noexcept {
        const int normalized = new_fd >= 0 ? new_fd : -1;
        if (fd_ == normalized) {
            return;
        }
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
        fd_ = normalized;
    }
    // 检查文件描述符是否有效
    bool Valid() const noexcept {
        return fd_ >= 0;
    }
    // 支持 if (fd) 和 if (!fd)
    explicit operator bool() const noexcept {
        return Valid();
    }

private:
    int fd_ = -1;
};

} // namespace edgeflow
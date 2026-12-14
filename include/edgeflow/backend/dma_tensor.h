#pragma once

// 统一从已配置的 DMA 池借槽位, 移动 owner 之前取出 fd 和映射
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/buffer_pool.h"

namespace edgeflow {

inline Status AcquireDmaTensor(BufferPool& pool, const TensorDesc& desc, Tensor& out) {
    BufferHandle slot;
    // 申请 DmaBuf 内存
    auto status = pool.Acquire(desc.ByteSize(), slot);
    if (!status.ok()) {
        return status;
    }
    const int fd = slot.DmaFd();
    auto* mapping = slot.Data();
    const auto bytes = slot.SizeBytes();
    if (fd < 0 || !mapping) {
        return Status::InvalidArgument("Mapped DMA pool required");
    }
    // 包装为 Tensor
    return Tensor::FromExternalDmaBuf(desc, fd, mapping, bytes, slot.IntoSharedOwner(), out);
}

} // namespace edgeflow

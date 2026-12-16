#include "edgeflow/core/status.h"

namespace edgeflow {

const char* ErrorCodeName(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::Ok:
        return "Ok";
    case ErrorCode::InvalidArgument:
        return "InvalidArgument";
    case ErrorCode::NotFound:
        return "NotFound";
    case ErrorCode::PermissionDenied:
        return "PermissionDenied";
    case ErrorCode::IoError:
        return "IoError";
    case ErrorCode::RuntimeError:
        return "RuntimeError";
    case ErrorCode::Unsupported:
        return "Unsupported";
    case ErrorCode::TimedOut:
        return "TimedOut";
    case ErrorCode::Cancelled:
        return "Cancelled";
    case ErrorCode::ResourceExhausted:
        return "ResourceExhausted";
    case ErrorCode::Unavailable:
        return "Unavailable";
    default:
        return "Unknown";
    }
}

/******************************* Status ***********************************************/

/**
 * 私有构造函数, 按错误码与错误信息构造 Status
 */
Status::Status(ErrorCode code, std::string message)
    : code_(code), message_(std::move(message)) {}

/**
 * 判断当前状态是否为成功
 */
bool Status::ok() const noexcept {
    return code_ == ErrorCode::Ok;
}

/**
 * 获取当前状态的错误码
 */
ErrorCode Status::code() const noexcept {
    return code_;
}

/**
 * 获取当前状态的错误描述信息
 */
const std::string& Status::message() const noexcept {
    return message_;
}

/**
 * 构造成功状态
 */
Status Status::Ok() {
    return Status();
}

/**
 * 构造非法参数错误状态
 */
Status Status::InvalidArgument(std::string message) {
    return Status(ErrorCode::InvalidArgument, std::move(message));
}

/**
 * 构造资源不存在错误状态
 */
Status Status::NotFound(std::string message) {
    return Status(ErrorCode::NotFound, std::move(message));
}

/**
 * 构造权限不足错误状态
 */
Status Status::PermissionDenied(std::string message) {
    return Status(ErrorCode::PermissionDenied, std::move(message));
}

/**
 * 构造文件或设备 I/O 错误状态
 */
Status Status::IoError(std::string message) {
    return Status(ErrorCode::IoError, std::move(message));
}

/**
 * 构造运行时错误状态
 */
Status Status::RuntimeError(std::string message) {
    return Status(ErrorCode::RuntimeError, std::move(message));
}

/**
 * 构造不支持操作错误状态
 */
Status Status::Unsupported(std::string message) {
    return Status(ErrorCode::Unsupported, std::move(message));
}

// 超时
Status Status::TimedOut(std::string message) {
    return Status(ErrorCode::TimedOut, std::move(message));
}

// 取消
// 取消边界: Queued 阶段支持实时超时淘汰与调用方主动取消
// 一旦进入 Running (已调用 rknn_run), 底层驱动不可安全强杀
// Worker 等待硬件自然返回后再标记状态并释放资源, 绝不做 pthread_cancel
Status Status::Cancelled(std::string message) {
    return Status(ErrorCode::Cancelled, std::move(message));
}

// 队列满拒绝
Status Status::ResourceExhausted(std::string message) {
    return Status(ErrorCode::ResourceExhausted, std::move(message));
}

// 调度器未启动或正在关闭
Status Status::Unavailable(std::string message) {
    return Status(ErrorCode::Unavailable, std::move(message));
}

} // namespace edgeflow
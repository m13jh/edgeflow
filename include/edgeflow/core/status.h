#pragma once

#include <string>

namespace edgeflow {

// 统一错误码
enum class ErrorCode {
    Ok = 0,            // 成功
    InvalidArgument,   // 无效参数
    NotFound,          // 资源未找到
    PermissionDenied,  // 权限不足
    IoError,           // IO错误
    RuntimeError,      // 运行错误
    Unsupported,       // 不支持
    TimedOut,          // 超时
    Cancelled,         // 取消
    ResourceExhausted, // 资源耗尽
    Unavailable,       // 不可用
};

const char* ErrorCodeName(ErrorCode code) noexcept;

/**
 * 统一操作返回状态
 *
 * TODO(Status 零分配 OOM 演进):
 * 1. 问题说明：
 *    当前 Status 内部使用 std::string 存储错误文本。在 64 位 GCC libstdc++ 下，std::string 的短字符串优化
 *    (SSO) 缓冲区上限为 15 字节（Clang libc++ 为 22 字节）。若在 catch (const std::bad_alloc&) 中传入超过
 *    15 字节的报错文本或动态拼接路径，构造 Status 时会再次触发 operator new 申请堆内存，在进程堆彻底耗尽的极端
 *    场景下可能二次抛出 std::bad_alloc 逃逸（目前项目中所有 OOM 报错暂统一限制为 <= 15 字节的 "out of memory"
 *    以确保走栈上 SSO 缓冲）。
 *
 * 2. 推荐 C++17 根治改法（将 message() 返回值升级为 std::string_view，同时兼容动态字符串与静态字面量视图）：
 *    class Status {
 *    public:
 *        std::string_view message() const noexcept {
 *            return !static_msg_.empty() ? static_msg_ : std::string_view(message_);
 *        }
 *        // 专供 catch (const std::bad_alloc&) 使用：编译期保证 noexcept、标准级零堆内存分配
 *        static Status OutOfMemory(std::string_view literal = "out of memory") noexcept {
 *            return Status(ErrorCode::RuntimeError, literal, StaticTag{});
 *        }
 *        // 原有 InvalidArgument / IoError / RuntimeError(std::string) 等工厂方法保持不变...
 *    private:
 *        struct StaticTag {};
 *        Status(ErrorCode code, std::string_view literal, StaticTag) noexcept
 *            : code_(code), static_msg_(literal) {}
 *        ErrorCode code_ = ErrorCode::Ok;
 *        std::string message_;           // 普通动态错误（如带文件路径拼接）使用
 *        std::string_view static_msg_{}; // OOM 等静态字面量错误只存指针+长度（16B），零堆分配
 *    };
 *    - 使用方式：catch (const std::bad_alloc&) { return Status::OutOfMemory("xxx: out of memory"); }
 *    - 影响范围：现有的流输出 (<< status.message())、比较 (==) 与查找 (find) 均无需修改；
 *      仅极少数直接写 "prefix: " + status.message() 字符串拼接的调用点需微调。
 */
class Status {
public:
    // 默认构造：表示操作成功
    Status() noexcept = default;
    // 判断操作是否成功
    bool ok() const noexcept;
    // 获取错误码
    ErrorCode code() const noexcept;
    // 获取错误信息
    const std::string& message() const noexcept;
    // 静态工厂方法
    static Status Ok();
    static Status InvalidArgument(std::string message);
    static Status NotFound(std::string message);
    static Status PermissionDenied(std::string message);
    static Status IoError(std::string message);
    static Status RuntimeError(std::string message);
    static Status Unsupported(std::string message);
    static Status TimedOut(std::string message);
    static Status Cancelled(std::string message);
    static Status ResourceExhausted(std::string message);
    static Status Unavailable(std::string message);

private:
    // 只允许通过工厂方法创建指定错误状态
    Status(ErrorCode code, std::string message);
    ErrorCode code_ = ErrorCode::Ok;
    std::string message_;
};

} // namespace edgeflow

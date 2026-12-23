cmake_minimum_required(VERSION 3.20)

# 1. 项目配置
project(edgeflow VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 功能开关
option(EDGEFLOW_WITH_RKNN "Enable RKNN backend" ON)
option(EDGEFLOW_WITH_RGA "Enable RGA preprocessing" ON)
option(EDGEFLOW_USE_BUNDLED_RKNN "Prefer bundled third_party/rknn/lib/<arch>/librknnrt.so when present" ON)

# 3. 查找公共依赖
find_package(JPEG REQUIRED) # 图像库
find_package(Threads REQUIRED) # 线程库
find_package(yaml-cpp REQUIRED) # yaml 库
if (NOT TARGET yaml-cpp::yaml-cpp AND TARGET yaml-cpp)
    add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()

# 4. 获取当前 Git Commit
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE EDGEFLOW_GIT_SHA
    RESULT_VARIABLE EDGEFLOW_GIT_RESULT # 进程的返回结果
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if (NOT EDGEFLOW_GIT_RESULT EQUAL 0 OR EDGEFLOW_GIT_SHA STREQUAL "")
    set(EDGEFLOW_GIT_SHA "unknown")
endif()

# 5. 创建核心静态库
add_library(edgeflow_core STATIC
    src/core/status.cpp
    src/core/system_probe.cpp
    src/core/image_io.cpp
    src/postprocess/classification.cpp
    src/core/latency_stats.cpp
    src/backend/tensor.cpp
    src/backend/mock/mock_backend.cpp
    src/core/sha256.cpp
    src/core/process_probe.cpp
    src/telemetry/benchmark.cpp
    src/telemetry/preprocess_benchmark.cpp
    src/telemetry/scheduler_benchmark.cpp
    src/postprocess/detection.cpp
    src/preprocess/frame.cpp
    src/preprocess/preprocessor.cpp
    src/preprocess/cpu/cpu_preprocessor.cpp
    src/core/dma_buf.cpp
    src/core/buffer_pool.cpp
    src/scheduler/request.cpp
    src/scheduler/bounded_queue.cpp
    src/scheduler/scheduler.cpp
    src/core/config.cpp
)

target_include_directories(edgeflow_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)

# JPEG 是 Core 的内部实现依赖
target_link_libraries(edgeflow_core
    PRIVATE
        JPEG::JPEG
        yaml-cpp::yaml-cpp 
    PUBLIC
        Threads::Threads
)

# 6. 编译宏
target_compile_definitions(edgeflow_core
    PUBLIC
        "EDGEFLOW_VERSION=\"${PROJECT_VERSION}\""
        "EDGEFLOW_GIT_COMMIT=\"${EDGEFLOW_GIT_SHA}\""
        # 项目构建方式, debug 或 release
        "EDGEFLOW_BUILD_TYPE=\"$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Unknown>\""
        # 处理器架构
        "EDGEFLOW_TARGET_ARCH=\"${CMAKE_SYSTEM_PROCESSOR}\""
        "EDGEFLOW_WITH_RKNN=$<BOOL:${EDGEFLOW_WITH_RKNN}>"
        "EDGEFLOW_WITH_RGA=$<BOOL:${EDGEFLOW_WITH_RGA}>"
)

# 7. 编译警告
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(edgeflow_core
        PUBLIC
            -Wall
            -Wextra
            -Wpedantic
    )
endif()

# 8. RKNN 后端
if (EDGEFLOW_WITH_RKNN)
    set(EDGEFLOW_BUNDLED_RKNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/lib/${CMAKE_SYSTEM_PROCESSOR}")
    if (EDGEFLOW_USE_BUNDLED_RKNN AND EXISTS "${EDGEFLOW_BUNDLED_RKNN_DIR}/librknnrt.so")
        # 方案 A: 优先链接工程内自包含的 librknnrt.so, 由 CMake 自动写入构建期 RUNPATH, 不触碰系统库
        find_library(RKNN_RUNTIME_LIB
            NAMES rknnrt
            PATHS "${EDGEFLOW_BUNDLED_RKNN_DIR}"
            NO_DEFAULT_PATH
        )
    else()
        find_library(RKNN_RUNTIME_LIB
            NAMES rknnrt
            PATHS /lib /usr/lib
        )
    endif()

    if (NOT RKNN_RUNTIME_LIB)
        message(FATAL_ERROR
            "RKNN runtime library librknnrt.so not found"
        )
    endif()

    add_library(edgeflow_rknn STATIC
        src/backend/rknn/rknn_context.cpp
        src/backend/rknn/rknn_backend.cpp
    )

    # SDK 头文件只对 RKNN 目标可见
    target_include_directories(edgeflow_rknn
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
    )

    target_link_libraries(edgeflow_rknn
        PUBLIC
            edgeflow_core
        PRIVATE
            ${RKNN_RUNTIME_LIB}
    )

    message(STATUS "RKNN runtime: ${RKNN_RUNTIME_LIB}")
endif()

# 9 RGA
if (EDGEFLOW_WITH_RGA)
    find_library(RGA_LIB
        NAMES rga
        PATHS /usr/lib/aarch64-linux-gnu /usr/lib /lib
    )

    find_path(RGA_INCLUDE_DIR 
        NAMES 
            rga/im2d.h 
        PATHS 
            /usr/include
    )

    if (NOT RGA_LIB OR NOT RGA_INCLUDE_DIR)
        message(FATAL_ERROR "RGA library or headers not found")
    endif()

    add_library(edgeflow_rga STATIC
        src/preprocess/rga/rga_preprocessor.cpp
    )

    target_include_directories(edgeflow_rga
        PRIVATE
            "${RGA_INCLUDE_DIR}"
    )

    target_link_libraries(edgeflow_rga
        PUBLIC
            edgeflow_core
        PRIVATE
            ${RGA_LIB}
    )
endif()

# 10. 命令行程序
add_executable(edgeflow
    apps/edgeflow.cpp
    apps/cli_common.cpp
    apps/cmd_doctor.cpp
    apps/cmd_validate.cpp
    apps/cmd_infer.cpp
    apps/cmd_bench.cpp
    apps/cmd_bench_preprocess.cpp
    apps/cmd_bench_scheduler.cpp
)

target_link_libraries(edgeflow
    PRIVATE edgeflow_core
)

# 仅 RKNN=ON 时链接 RKNN 后端
if (EDGEFLOW_WITH_RKNN)
    target_link_libraries(edgeflow
        PRIVATE edgeflow_rknn
    )

    # 纯净原生 RKNN C API 对照基准程序 (零 EdgeFlow 依赖, 用于公平性能对比)
    add_executable(native_rknn_bench
        benchmarks/native_rknn_bench.cpp
    )

    target_include_directories(native_rknn_bench
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
    )

    target_link_libraries(native_rknn_bench
        PRIVATE
            ${RKNN_RUNTIME_LIB}
            JPEG::JPEG
    )

    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(native_rknn_bench
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
        )
    endif()
endif()

# 仅 RGA=ON 时链接 RGA
if (EDGEFLOW_WITH_RGA)
    target_link_libraries(edgeflow
        PRIVATE edgeflow_rga
    )
endif()

# 11. 自动化测试
enable_testing()

add_test(
    NAME edgeflow_version
    COMMAND edgeflow version
)

add_executable(edgeflow_unit_tests
    tests/unit/test_core.cpp
)

target_link_libraries(edgeflow_unit_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_unit_tests
    COMMAND edgeflow_unit_tests
)

add_executable(edgeflow_config_tests
    tests/unit/test_config.cpp
)

target_link_libraries(edgeflow_config_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_config_tests
    COMMAND edgeflow_config_tests
)

add_executable(edgeflow_preprocess_tests
    tests/unit/test_preprocess.cpp
)

target_link_libraries(edgeflow_preprocess_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_preprocess_tests
    COMMAND edgeflow_preprocess_tests
)

add_executable(edgeflow_buffer_pool_tests
    tests/unit/test_buffer_pool.cpp
)

target_link_libraries(edgeflow_buffer_pool_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_buffer_pool_tests
    COMMAND edgeflow_buffer_pool_tests
)

add_executable(edgeflow_scheduler_queue_tests
    tests/unit/test_scheduler_queue.cpp
)

target_link_libraries(edgeflow_scheduler_queue_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_scheduler_queue_tests
    COMMAND edgeflow_scheduler_queue_tests
)
set_tests_properties(edgeflow_scheduler_queue_tests PROPERTIES TIMEOUT 120)

add_executable(edgeflow_scheduler_tests
    tests/unit/test_scheduler.cpp
)

target_link_libraries(edgeflow_scheduler_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_scheduler_tests
    COMMAND edgeflow_scheduler_tests
)
set_tests_properties(edgeflow_scheduler_tests PROPERTIES TIMEOUT 120)

add_executable(edgeflow_dma_buf_tests
    tests/hardware/test_dma_buf.cpp
)

target_link_libraries(edgeflow_dma_buf_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_dma_buf_tests
    COMMAND edgeflow_dma_buf_tests
)

add_test(
    NAME edgeflow_cli_tests
    COMMAND /bin/bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cli.sh" "$<TARGET_FILE:edgeflow>"
)

add_executable(edgeflow_fault_injection_tests
    tests/fault_injection/test_fault_injection.cpp
)

target_link_libraries(edgeflow_fault_injection_tests
    PRIVATE edgeflow_core
)

if (EDGEFLOW_WITH_RKNN)
    target_link_libraries(edgeflow_fault_injection_tests
        PRIVATE edgeflow_rknn
    )
endif()

add_test(
    NAME edgeflow_fault_injection_tests
    COMMAND edgeflow_fault_injection_tests
)

add_executable(edgeflow_scheduler_fault_tests
    tests/fault_injection/test_scheduler_faults.cpp
)

target_link_libraries(edgeflow_scheduler_fault_tests
    PRIVATE edgeflow_core
)

add_test(
    NAME edgeflow_scheduler_fault_tests
    COMMAND edgeflow_scheduler_fault_tests
)
set_tests_properties(edgeflow_scheduler_fault_tests PROPERTIES TIMEOUT 120)

if (EDGEFLOW_WITH_RKNN)
    add_executable(edgeflow_rknn_tests
        tests/hardware/test_rknn_context.cpp
    )

    target_link_libraries(edgeflow_rknn_tests
        PRIVATE edgeflow_rknn
    )

    add_test(
        NAME edgeflow_rknn_tests
        COMMAND edgeflow_rknn_tests
    )

    add_executable(step5_probe
        tests/hardware/step5_probe.cpp
    )

    target_include_directories(step5_probe
        SYSTEM PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
    )

    target_link_libraries(step5_probe
        PRIVATE
            edgeflow_core
            ${RKNN_RUNTIME_LIB}
    )
endif()

if (EDGEFLOW_WITH_RGA)
    add_executable(edgeflow_rga_tests
        tests/hardware/test_rga_preprocessor.cpp
    )

    target_link_libraries(edgeflow_rga_tests
        PRIVATE edgeflow_rga
    )

    add_test(
        NAME edgeflow_rga_tests
        COMMAND edgeflow_rga_tests
    )
endif()

if (EDGEFLOW_WITH_RKNN AND EDGEFLOW_WITH_RGA)
    # 双核调度验收只链接板端目标，离线核心保持无 SDK 依赖
    add_executable(edgeflow_scheduler_rknn_tests
        tests/hardware/test_scheduler_rknn.cpp
    )
    add_test(
        NAME edgeflow_scheduler_rknn_tests
        COMMAND edgeflow_scheduler_rknn_tests
    )
    set_tests_properties(edgeflow_scheduler_rknn_tests
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            TIMEOUT 180
    )

    add_executable(edgeflow_step5_tests
        tests/hardware/test_step5.cpp
    )

    add_executable(step5_ab
        benchmarks/step5_ab.cpp
    )

    add_executable(worker_scaling_bench
        benchmarks/worker_scaling_bench.cpp
    )

    foreach(target IN ITEMS edgeflow_step5_tests step5_ab edgeflow_scheduler_rknn_tests worker_scaling_bench)
        target_compile_definitions(${target}
            PRIVATE
                STEP5_YOLO="${CMAKE_CURRENT_SOURCE_DIR}/models/yolov8n.rknn"
                STEP5_BUS="${CMAKE_CURRENT_SOURCE_DIR}/models/bus.jpg"
        )
        target_link_libraries(${target}
            PRIVATE
                edgeflow_rknn
                edgeflow_rga
        )
    endforeach()

    target_include_directories(step5_ab
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/telemetry"
    )

    add_test(
        NAME edgeflow_step5_tests
        COMMAND edgeflow_step5_tests
    )
    set_tests_properties(edgeflow_step5_tests PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(p3_probe
        tests/hardware/p3_probe.cpp
    )

    target_include_directories(p3_probe
        SYSTEM PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
            "${RGA_INCLUDE_DIR}"
    )

    target_link_libraries(p3_probe
        PRIVATE
            edgeflow_core
            ${RKNN_RUNTIME_LIB}
            ${RGA_LIB}
    )
endif()
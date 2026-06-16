cmake_minimum_required(VERSION 3.18)
project(RoboticArmControl VERSION 1.0.0 LANGUAGES CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable PIC
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------------
# 1. Fetch Eigen Library (Header-only, direct download to avoid path limits)
# -----------------------------------------------------------------------------
set(EIGEN_DIR "${CMAKE_BINARY_DIR}/eigen")
set(EIGEN_EXTRACTED_DIR "${EIGEN_DIR}/eigen-3.4.0")

if(NOT EXISTS "${EIGEN_EXTRACTED_DIR}")
    message(STATUS "Downloading Eigen 3.4.0...")
    file(DOWNLOAD 
        "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip"
        "${CMAKE_BINARY_DIR}/eigen.zip"
        SHOW_PROGRESS
    )
    message(STATUS "Extracting Eigen...")
    file(ARCHIVE_EXTRACT
        INPUT "${CMAKE_BINARY_DIR}/eigen.zip"
        DESTINATION "${EIGEN_DIR}"
    )
    file(REMOVE "${CMAKE_BINARY_DIR}/eigen.zip")
endif()

# Create interface target for Eigen
add_library(Eigen INTERFACE)
target_include_directories(Eigen INTERFACE "${EIGEN_EXTRACTED_DIR}")
add_library(Eigen3::Eigen ALIAS Eigen)

# -----------------------------------------------------------------------------
# 2. Fetch ONNX Runtime Prebuilt Binaries (Direct download to avoid path limits)
# -----------------------------------------------------------------------------
if(WIN32)
    set(ONNX_URL "https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-win-x64-1.16.3.zip")
    set(ONNX_FOLDER "onnxruntime-win-x64-1.16.3")
elseif(UNIX AND NOT APPLE)
    set(ONNX_URL "https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz")
    set(ONNX_FOLDER "onnxruntime-linux-x64-1.16.3")
else()
    message(FATAL_ERROR "Unsupported platform for automated ONNX Runtime download.")
endif()

set(ONNX_DIR "${CMAKE_BINARY_DIR}/onnxruntime")
set(ONNX_ROOT "${ONNX_DIR}/${ONNX_FOLDER}")

if(NOT EXISTS "${ONNX_ROOT}")
    message(STATUS "Downloading ONNX Runtime 1.16.3...")
    file(DOWNLOAD 
        "${ONNX_URL}"
        "${CMAKE_BINARY_DIR}/onnxruntime.zip"
        SHOW_PROGRESS
    )
    message(STATUS "Extracting ONNX Runtime...")
    file(ARCHIVE_EXTRACT
        INPUT "${CMAKE_BINARY_DIR}/onnxruntime.zip"
        DESTINATION "${ONNX_DIR}"
    )
    file(REMOVE "${CMAKE_BINARY_DIR}/onnxruntime.zip")
endif()

# Define imported target for ONNX Runtime
add_library(onnxruntime SHARED IMPORTED)
set(ONNX_INCLUDE_DIR "${ONNX_ROOT}/include")

if(WIN32)
    set(ONNX_LIB "${ONNX_ROOT}/lib/onnxruntime.lib")
    set(ONNX_DLL "${ONNX_ROOT}/lib/onnxruntime.dll")
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_IMPLIB "${ONNX_LIB}"
        IMPORTED_LOCATION "${ONNX_DLL}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNX_INCLUDE_DIR}"
    )
else()
    set(ONNX_LIB "${ONNX_ROOT}/lib/libonnxruntime.so")
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ONNX_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNX_INCLUDE_DIR}"
    )
endif()

# -----------------------------------------------------------------------------
# 3. Core Robotic Arm Control Shared Library
# -----------------------------------------------------------------------------
add_library(arm_control_lib STATIC
    include/kinematics.hpp
    include/trajectory_planner.hpp
    include/obstacle_avoidance.hpp
    include/control_loop.hpp
    src/kinematics.cpp
    src/trajectory_planner.cpp
    src/obstacle_avoidance.cpp
    src/control_loop.cpp
)

target_include_directories(arm_control_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(arm_control_lib PUBLIC Eigen3::Eigen)

# -----------------------------------------------------------------------------
# 4. Executables
# -----------------------------------------------------------------------------

# A. Algorithmic Control System (Traditional Controller & Planner)
add_executable(algorithmic_control_system src/main_algorithmic.cpp)
target_link_libraries(algorithmic_control_system PRIVATE arm_control_lib)

# B. Dataset Generator (uses analytical IK to generate training examples)
add_executable(generate_dataset src/generate_dataset.cpp)
target_link_libraries(generate_dataset PRIVATE arm_control_lib)

# C. ML-based Kinematics Solver (links to ONNX Runtime)
add_executable(ml_control_system
    src/main_ml.cpp
    src/ml_kinematics.cpp
    include/ml_kinematics.hpp
)
target_link_libraries(ml_control_system PRIVATE arm_control_lib onnxruntime)

# D. Benchmark (compares analytical vs ML performance)
add_executable(benchmark
    src/benchmark.cpp
    src/ml_kinematics.cpp
    include/ml_kinematics.hpp
)
target_link_libraries(benchmark PRIVATE arm_control_lib onnxruntime)

# -----------------------------------------------------------------------------
# 5. Post-Build Commands (Windows DLL Copying)
# -----------------------------------------------------------------------------
if(WIN32)
    # Copy ONNX Runtime DLL to executable folders for running on Windows
    add_custom_command(TARGET ml_control_system POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNX_DLL}"
        $<TARGET_FILE_DIR:ml_control_system>
    )
    add_custom_command(TARGET benchmark POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNX_DLL}"
        $<TARGET_FILE_DIR:benchmark>
    )
endif()

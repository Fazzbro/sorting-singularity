cmake_minimum_required(VERSION 3.20)
project(sorting_singularity VERSION 4.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SINGULARITY_BUILD_TESTS "Build verification test suites" ON)
option(SINGULARITY_BUILD_BENCHMARKS "Build benchmark executables" ON)
option(SINGULARITY_ENABLE_NATIVE_ARCH "Enable AVX2/BMI2/native SIMD codegen on x86-64" ON)
option(SINGULARITY_ENABLE_SANITIZERS "Enable ASan + UBSan (Clang/GCC) or ASan (MSVC)" OFF)
option(SINGULARITY_ENABLE_TSAN "Enable ThreadSanitizer (Clang/GCC only)" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Threads REQUIRED)

# -----------------------------------------------------------------------------
# Public Production Library Target: singularity::singularity
# Zero dependency on benchmark headers or research prototypes.
# -----------------------------------------------------------------------------
add_library(singularity STATIC
    algorithms/final_algorithm.cpp
    algorithms/pext_radix.cpp
)
add_library(singularity::singularity ALIAS singularity)

target_include_directories(singularity
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/algorithms>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(singularity PUBLIC Threads::Threads)

# Compiler flags
if(MSVC)
    target_compile_options(singularity PUBLIC /EHsc /W3)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(singularity PUBLIC /O2 /Oi /Ot)
    endif()
    if(SINGULARITY_ENABLE_NATIVE_ARCH)
        target_compile_options(singularity PUBLIC /arch:AVX2)
    else()
        target_compile_definitions(singularity PUBLIC SINGULARITY_PORTABLE_ONLY=1)
    endif()
    if(SINGULARITY_ENABLE_SANITIZERS)
        target_compile_options(singularity PUBLIC /fsanitize=address /Zi)
    endif()
else()
    target_compile_options(singularity PUBLIC -Wall -Wextra)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(singularity PUBLIC -O3)
    endif()
    if(SINGULARITY_ENABLE_NATIVE_ARCH)
        target_compile_options(singularity PUBLIC -march=native -mavx2 -mbmi2 -mpopcnt)
    else()
        target_compile_definitions(singularity PUBLIC SINGULARITY_PORTABLE_ONLY=1)
    endif()
    if(SINGULARITY_ENABLE_SANITIZERS)
        target_compile_options(singularity PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
        target_link_options(singularity PUBLIC -fsanitize=address,undefined)
    elseif(SINGULARITY_ENABLE_TSAN)
        target_compile_options(singularity PUBLIC -fsanitize=thread -fno-omit-frame-pointer -g)
        target_link_options(singularity PUBLIC -fsanitize=thread)
    endif()
endif()

# -----------------------------------------------------------------------------
# Research & Benchmark Support Library: singularity_core (backward-compatible)
# -----------------------------------------------------------------------------
if(SINGULARITY_ENABLE_NATIVE_ARCH)
    add_library(singularity_core STATIC
        algorithms/candidate_01.cpp
        algorithms/candidate_02.cpp
        algorithms/candidate_03.cpp
        benchmarks/datasets.cpp
    )
else()
    add_library(singularity_core STATIC
        benchmarks/datasets.cpp
    )
endif()
target_link_libraries(singularity_core PUBLIC singularity)
target_include_directories(singularity_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
)

# -----------------------------------------------------------------------------
# Verification Test Suites
# -----------------------------------------------------------------------------
if(SINGULARITY_BUILD_TESTS)
    enable_testing()

    if(SINGULARITY_ENABLE_NATIVE_ARCH)
        add_executable(test_correctness tests/correctness.cpp)
        target_link_libraries(test_correctness PRIVATE singularity_core)
        add_test(NAME Correctness COMMAND test_correctness)

        add_executable(test_adversarial tests/adversarial.cpp)
        target_link_libraries(test_adversarial PRIVATE singularity_core)
        add_test(NAME Adversarial COMMAND test_adversarial)

        add_executable(test_stress tests/stress.cpp)
        target_link_libraries(test_stress PRIVATE singularity_core)
        add_test(NAME Stress COMMAND test_stress)

        add_executable(test_audit_torture tests/audit_torture.cpp)
        target_link_libraries(test_audit_torture PRIVATE singularity_core)
        add_test(NAME AuditTorture COMMAND test_audit_torture)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v3_comprehensive.cpp")
        add_executable(test_v3_comprehensive tests/v3_comprehensive.cpp)
        target_link_libraries(test_v3_comprehensive PRIVATE singularity_core)
        add_test(NAME V3Comprehensive COMMAND test_v3_comprehensive)
    endif()
endif()

# -----------------------------------------------------------------------------
# Benchmark Executables
# -----------------------------------------------------------------------------
if(SINGULARITY_BUILD_BENCHMARKS AND SINGULARITY_ENABLE_NATIVE_ARCH)
    add_executable(benchmark_lab benchmarks/benchmark.cpp)
    target_compile_definitions(benchmark_lab PRIVATE SINGULARITY_INCLUDE_FINAL=1)
    target_link_libraries(benchmark_lab PRIVATE singularity_core)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/real_world_bench.cpp")
        add_executable(real_world_bench benchmarks/real_world_bench.cpp)
        target_link_libraries(real_world_bench PRIVATE singularity_core)
    endif()
endif()

# -----------------------------------------------------------------------------
# Install & CMake Package Export (find_package / FetchContent ready)
# -----------------------------------------------------------------------------
install(TARGETS singularity
    EXPORT SortingSingularityTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT SortingSingularityTargets
    FILE SortingSingularityTargets.cmake
    NAMESPACE singularity::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SortingSingularity
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SortingSingularityConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/SortingSingularityConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SortingSingularity
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SortingSingularityConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/SortingSingularityConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/SortingSingularityConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SortingSingularity
)

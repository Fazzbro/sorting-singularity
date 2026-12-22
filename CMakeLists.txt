cmake_minimum_required(VERSION 3.20)
project(sorting_singularity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /Oi /Ot /arch:AVX2 /EHsc /W3)
else()
    add_compile_options(-O3 -march=native -mavx2 -mbmi2 -mpopcnt -Wall -Wextra)
endif()

add_library(singularity_core STATIC
    algorithms/candidate_01.cpp
    algorithms/candidate_02.cpp
    algorithms/candidate_03.cpp
    algorithms/final_algorithm.cpp
    algorithms/pext_radix.cpp
    benchmarks/datasets.cpp
)
target_include_directories(singularity_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
)

add_executable(test_correctness tests/correctness.cpp)
target_link_libraries(test_correctness PRIVATE singularity_core)

add_executable(test_adversarial tests/adversarial.cpp)
target_link_libraries(test_adversarial PRIVATE singularity_core)

add_executable(test_stress tests/stress.cpp)
target_link_libraries(test_stress PRIVATE singularity_core)

add_executable(test_audit_torture tests/audit_torture.cpp)
target_link_libraries(test_audit_torture PRIVATE singularity_core)

add_executable(benchmark_lab benchmarks/benchmark.cpp)
target_compile_definitions(benchmark_lab PRIVATE SINGULARITY_INCLUDE_FINAL=1)
target_link_libraries(benchmark_lab PRIVATE singularity_core)

enable_testing()
add_test(NAME Correctness COMMAND test_correctness)
add_test(NAME Adversarial COMMAND test_adversarial)
add_test(NAME Stress COMMAND test_stress)
add_test(NAME AuditTorture COMMAND test_audit_torture)

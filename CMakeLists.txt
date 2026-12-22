cmake_minimum_required(VERSION 3.28)
project(neural_nets LANGUAGES CXX C)

find_package(OpenMP REQUIRED COMPONENTS CXX)

Include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.3.0 # or a later release
)

FetchContent_MakeAvailable(Catch2)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED "ON")

# Locate OpenBLAS
set(BLA_VENDOR OpenBLAS)
find_package(BLAS REQUIRED)

add_executable(matmul
    src/main.cpp
    src/matrix.cpp
)

# -march=native lets the compiler use the AVX instructions of this CPU (otherwise SIMD is only SSE2)
target_compile_options(matmul PRIVATE -Wall -Wextra -O3 -march=native)
target_include_directories(matmul PRIVATE
    "include"
    $ENV{mkOpenblasInc}
)
target_link_libraries(matmul PRIVATE
    BLAS::BLAS
    OpenMP::OpenMP_CXX
)

# MLP training driver: trains a 3-64-64-1 network on a .mtx dataset
add_executable(train
    src/train.cpp
    src/matrix.cpp
)
target_compile_options(train PRIVATE -Wall -Wextra -O3 -march=native)
target_include_directories(train PRIVATE
    "include"
)
target_link_libraries(train PRIVATE
    OpenMP::OpenMP_CXX
)

# scalability driver (one CSV line per run), used by scripts/scaling.sh
add_executable(scaling
    src/scaling.cpp
    src/matrix.cpp
)
target_compile_options(scaling PRIVATE -Wall -Wextra -O3 -march=native)
target_include_directories(scaling PRIVATE
    "include"
    $ENV{mkOpenblasInc}
)
target_link_libraries(scaling PRIVATE
    BLAS::BLAS
    OpenMP::OpenMP_CXX
)

# OMP_WAIT_POLICY=passive: idle OpenMP threads stop spinning, otherwise they steal the cores from OBLAS (and vice versa)
add_custom_target(run
    COMMAND ${CMAKE_COMMAND} -E env OMP_WAIT_POLICY=passive $<TARGET_FILE:matmul>
    DEPENDS matmul
    WORKING_DIRECTORY ${CMAKE_PROJECT_DIR}
)

# Testing
add_executable(tests
    test/test_matrix.cpp
    test/test_matmul.cpp
    test/test_mlp.cpp

    src/matrix.cpp
)

target_compile_options(tests PRIVATE -Wall -Wextra -O3 -march=native)
target_link_libraries(tests PRIVATE
    Catch2::Catch2WithMain
    BLAS::BLAS
    OpenMP::OpenMP_CXX
)
target_include_directories(tests PRIVATE
    "include"
    $ENV{mkOpenblasInc}
)

include(CTest)
include(Catch)
catch_discover_tests(tests)
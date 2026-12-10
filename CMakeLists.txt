cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()
set(CMAKE_CUDA_ARCHITECTURES native)

project(go_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")

find_package(CUDAToolkit REQUIRED)

add_library(go_core src/go/board.cpp src/go/ladder.cpp)
target_include_directories(go_core PUBLIC src)

# The ladder reader for Python (python/gonet/ladder.py), so training matches the engine.
add_library(dimwit_ladder SHARED src/go/board.cpp src/go/ladder.cpp src/tools/ladder_lib.cpp)
target_include_directories(dimwit_ladder PRIVATE src)
add_library(dimwit_race SHARED src/go/board.cpp src/go/race.cpp src/tools/race_lib.cpp)
target_include_directories(dimwit_race PRIVATE src)

add_library(go_nn src/nn/weights.cpp src/nn/cuda_net.cu)
target_link_libraries(go_nn PUBLIC go_core CUDA::cublas CUDA::cudart)

find_package(Threads REQUIRED)
add_library(go_search src/search/mcts.cpp src/search/parallel.cpp src/search/alphabeta.cpp)
target_link_libraries(go_search PUBLIC go_core Threads::Threads)

find_library(ZSTD_LIBRARY zstd REQUIRED)
add_library(go_selfplay src/selfplay/selfplay.cpp src/selfplay/match.cpp)
target_link_libraries(go_selfplay PUBLIC go_search go_nn ${ZSTD_LIBRARY})

add_executable(selfplay src/tools/selfplay_main.cpp)
target_link_libraries(selfplay PRIVATE go_selfplay)

add_executable(match src/tools/match_main.cpp)
target_link_libraries(match PRIVATE go_selfplay)

add_library(go_gtp src/gtp/gtp.cpp src/gtp/analysis.cpp)
target_link_libraries(go_gtp PUBLIC go_search)

add_executable(gtp src/tools/gtp_main.cpp)
target_link_libraries(gtp PRIVATE go_gtp go_nn)

add_executable(explain_search src/tools/explain_search.cpp)
target_link_libraries(explain_search PRIVATE go_search go_nn)

add_executable(search_bench src/tools/search_bench.cpp)
target_link_libraries(search_bench PRIVATE go_search go_nn)

enable_testing()

add_executable(test_search tests/test_search.cpp)
target_link_libraries(test_search PRIVATE go_search)
add_test(NAME search COMMAND test_search)

add_executable(test_parallel tests/test_parallel.cpp)
target_link_libraries(test_parallel PRIVATE go_search)
add_test(NAME parallel COMMAND test_parallel)

add_executable(test_gtp tests/test_gtp.cpp)
target_link_libraries(test_gtp PRIVATE go_gtp)
add_test(NAME gtp COMMAND test_gtp)

add_executable(test_board tests/test_board.cpp)
target_link_libraries(test_board PRIVATE go_core)
# The tests use their own CHECK macro, so they stay active in Release builds.
add_test(NAME board COMMAND test_board)

add_executable(bench_board tests/bench_board.cpp)
target_link_libraries(bench_board PRIVATE go_core)

add_executable(nn_parity tests/nn_parity.cpp)
target_link_libraries(nn_parity PRIVATE go_nn)

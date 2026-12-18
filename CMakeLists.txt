cmake_minimum_required(VERSION 3.18)
project(agamemnon LANGUAGES CXX)

# ----------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------
option(AGA_CUDA "Build the CUDA execution backend" OFF)
option(AGA_NATIVE "Optimize for the build host CPU (-march=native)" ON)
option(AGA_ASAN "Build with AddressSanitizer" OFF)
option(AGA_UBSAN "Build with UndefinedBehaviorSanitizer (abort on the first report)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# ----------------------------------------------------------------------------
# Threads
# ----------------------------------------------------------------------------
find_package(Threads REQUIRED)

# CUDA architecture default must be set BEFORE any target is created so targets
# inherit it (e.g. sm_60 for a Tesla P100). "native" detects this machine's GPU.
if(AGA_CUDA AND NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# ----------------------------------------------------------------------------
# Core engine library (backend-agnostic, always CPU-capable)
# ----------------------------------------------------------------------------
file(GLOB_RECURSE AGA_CORE_SOURCES CONFIGURE_DEPENDS
  engine/core/*.cpp
  engine/memory/*.cpp
  engine/kernels/cpu/*.cpp
  engine/model/*.cpp
  engine/tokenizer/*.cpp
  engine/runtime/*.cpp
  engine/distributed/*.cpp
)
# Server library sources (HTTP + OpenAI translation), excluding the main() entrypoint.
list(APPEND AGA_CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/engine/server/http.cpp)

add_library(aga STATIC ${AGA_CORE_SOURCES})
target_include_directories(aga PUBLIC engine/include)
target_link_libraries(aga PUBLIC Threads::Threads)

if(AGA_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    # Apply to C++ sources only (NOT .cu — nvcc rejects -march=native), so the
    # CPU kernels stay vectorized (AVX2/AVX-512) even in a CUDA-enabled build.
    target_compile_options(aga PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  endif()
endif()

if(AGA_ASAN)
  target_compile_options(aga PUBLIC -fsanitize=address -fno-omit-frame-pointer)
  target_link_options(aga PUBLIC -fsanitize=address)
endif()
if(AGA_UBSAN)
  # -fno-sanitize=alignment: tensor data in our safetensors files is not aligned
  # yet (tictacguy/Agamemnon#20); every other UB check aborts the run.
  target_compile_options(aga PUBLIC -fsanitize=undefined -fno-sanitize=alignment
                         -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  target_link_options(aga PUBLIC -fsanitize=undefined)
endif()

# ----------------------------------------------------------------------------
# io_uring (optional, Linux) — deep-queue async reads for the expert prefetcher.
# When liburing is present the background warm path submits many reads at once so
# the storage array pipelines them; otherwise it falls back to serial pread.
# ----------------------------------------------------------------------------
option(AGA_URING "Use io_uring for async expert reads if liburing is found" ON)
if(AGA_URING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_path(URING_INCLUDE_DIR liburing.h)
  find_library(URING_LIBRARY uring)
  if(URING_INCLUDE_DIR AND URING_LIBRARY)
    target_include_directories(aga PRIVATE ${URING_INCLUDE_DIR})
    target_link_libraries(aga PUBLIC ${URING_LIBRARY})
    target_compile_definitions(aga PRIVATE AGA_HAVE_URING=1)
    message(STATUS "agamemnon: io_uring ENABLED (${URING_LIBRARY})")
  else()
    message(STATUS "agamemnon: liburing not found — expert prefetch uses pread")
  endif()
else()
  message(STATUS "agamemnon: io_uring disabled (not Linux or -DAGA_URING=OFF)")
endif()

# ----------------------------------------------------------------------------
# CUDA backend (optional — enabled on GPU servers with -DAGA_CUDA=ON)
# ----------------------------------------------------------------------------
if(AGA_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  file(GLOB_RECURSE AGA_CUDA_SOURCES CONFIGURE_DEPENDS
       engine/kernels/cuda/*.cu engine/cuda/*.cu)
  target_sources(aga PRIVATE ${AGA_CUDA_SOURCES})
  set_target_properties(aga PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")  # e.g. sm_60 for a P100
  target_compile_definitions(aga PUBLIC AGA_HAVE_CUDA=1)
  target_link_libraries(aga PUBLIC CUDA::cudart)
  # Note: with separable compilation the device linker (nvlink) is handed the
  # host link libs (pthread/rt/dl) and prints harmless
  #   "nvlink warning : Skipping incompatible '.../librt.a' ... for -lrt"
  # It is skipping host-only static archives it doesn't need for the device link;
  # the build is unaffected. setup.sh filters these from its output.
  message(STATUS "agamemnon: CUDA backend ENABLED (arch: ${CMAKE_CUDA_ARCHITECTURES})")
else()
  message(STATUS "agamemnon: CUDA backend disabled (CPU-only build)")
endif()

# ----------------------------------------------------------------------------
# Executables
# ----------------------------------------------------------------------------
add_executable(aga-run cli/main.cpp cli/selfcheck.cpp)
target_link_libraries(aga-run PRIVATE aga)

add_executable(aga-serve engine/server/main.cpp)
target_link_libraries(aga-serve PRIVATE aga)

add_executable(aga-fse-pack cli/fse_pack.cpp)
target_link_libraries(aga-fse-pack PRIVATE aga)

install(TARGETS aga-run aga-serve aga-fse-pack RUNTIME DESTINATION bin)

# Test helper for tests/special_tokens.sh (not installed).
add_executable(decode_ids tests/decode_ids.cpp)
target_link_libraries(decode_ids PRIVATE aga)

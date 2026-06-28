cmake_minimum_required(VERSION 3.14)
project(LinearRegressionServer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Automatically download and build Microsoft SEAL
include(FetchContent)
FetchContent_Declare(
    SEAL
    GIT_REPOSITORY https://github.com/microsoft/SEAL.git
    GIT_TAG v4.1.1 # Stable 4.1 release
)

# Disable SEAL examples and tests to save build time
set(SEAL_BUILD_EXAMPLES OFF CACHE BOOL "Build SEAL examples" FORCE)
set(SEAL_BUILD_TESTS OFF CACHE BOOL "Build SEAL tests" FORCE)

# Disable optional third-party dependencies that break on modern CMake (e.g. ZLIB)
set(SEAL_USE_ZLIB OFF CACHE BOOL "Use ZLIB" FORCE)
set(SEAL_USE_ZSTD OFF CACHE BOOL "Use Zstandard" FORCE)
set(SEAL_USE_MSGSL OFF CACHE BOOL "Use Microsoft GSL" FORCE)

FetchContent_MakeAvailable(SEAL)

# Add our server library
add_library(linear_regression_seal src/LinearRegressionServer.cpp)
target_include_directories(linear_regression_seal PUBLIC include)
target_link_libraries(linear_regression_seal PUBLIC SEAL::seal)

# Add test executable
add_executable(test_linear_regression src/test_main.cpp)
target_link_libraries(test_linear_regression PRIVATE linear_regression_seal)

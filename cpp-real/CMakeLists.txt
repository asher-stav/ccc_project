cmake_minimum_required(VERSION 3.14)
project(LinearRegressionServer C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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

find_package(helib QUIET)
if(NOT helib_FOUND)
    message(STATUS "HElib not found locally. Fetching from GitHub...")
    FetchContent_Declare(
        helib
        GIT_REPOSITORY https://github.com/homenc/HElib.git
        GIT_TAG v2.3.0
    )
    # HElib might require NTL and GMP which are hard to build on MSVC.
    # We will attempt to build it, but it may fail on Windows without them.
    set(ENABLE_TEST OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(helib)
endif()

# Add Linear Regression library
add_library(linear_regression_seal src/LinearRegressionSeal.cpp)
target_include_directories(linear_regression_seal PUBLIC include)
target_link_libraries(linear_regression_seal PUBLIC SEAL::seal)

# Add Linear Regression HElib library
add_library(linear_regression_helib src/LinearRegressionHelib.cpp)
target_include_directories(linear_regression_helib PUBLIC include)
target_link_libraries(linear_regression_helib PUBLIC helib)

# Add Decision Tree library
add_library(decision_tree_seal src/DecisionTreeSeal.cpp)
target_include_directories(decision_tree_seal PUBLIC include)
target_link_libraries(decision_tree_seal PUBLIC SEAL::seal)

# Add Decision Tree HElib library
add_library(decision_tree_helib src/DecisionTreeHelib.cpp)
target_include_directories(decision_tree_helib PUBLIC include)
target_link_libraries(decision_tree_helib PUBLIC helib)

# Add Decision Tree HElib Boolean library
add_library(decision_tree_helib_boolean src/DecisionTreeHelibBoolean.cpp)
target_include_directories(decision_tree_helib_boolean PUBLIC include)
target_link_libraries(decision_tree_helib_boolean PUBLIC helib)


# Add test executables
add_executable(test_lr_seal src/test_lr_seal.cpp)
target_link_libraries(test_lr_seal PRIVATE linear_regression_seal)

add_executable(test_dt_seal src/test_dt_seal.cpp)
target_link_libraries(test_dt_seal PRIVATE decision_tree_seal)

add_executable(test_lr_helib src/test_lr_helib.cpp)
target_link_libraries(test_lr_helib PRIVATE linear_regression_helib)

add_executable(test_dt_helib src/test_dt_helib.cpp)
target_link_libraries(test_dt_helib PRIVATE decision_tree_helib)

add_executable(test_dt_helib_boolean src/test_dt_helib_boolean.cpp)
target_link_libraries(test_dt_helib_boolean PRIVATE decision_tree_helib_boolean)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_CMAKE_DIR_RESULT
    )
    if(PYBIND11_CMAKE_DIR_RESULT EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)
endif()

pybind11_add_module(_cpp_real src/bindings.cpp)
target_link_libraries(_cpp_real PRIVATE 
    linear_regression_seal 
    linear_regression_helib 
    decision_tree_seal 
    decision_tree_helib 
    decision_tree_helib_boolean)


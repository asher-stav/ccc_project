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

find_package(tfhe QUIET)
if(NOT tfhe_FOUND)
    message(STATUS "TFHE not found locally. Fetching from GitHub...")
    FetchContent_Declare(
        tfhe
        GIT_REPOSITORY https://github.com/tfhe/tfhe.git
        GIT_TAG master
        SOURCE_SUBDIR src
    )
    set(ENABLE_SPQLIOS_FMA ON CACHE BOOL "" FORCE)
    set(ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(tfhe)
    set(TFHE_LIBRARY tfhe-spqlios-fma)
    # TFHE headers are flat in src/include, but we #include <tfhe/tfhe.h>
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/tfhe_includes/tfhe)
    execute_process(COMMAND cp -a ${tfhe_SOURCE_DIR}/src/include/. ${CMAKE_BINARY_DIR}/tfhe_includes/tfhe/)
    set(TFHE_INCLUDE_DIR ${CMAKE_BINARY_DIR}/tfhe_includes)
else()
    find_library(TFHE_LIBRARY NAMES tfhe-spqlios-fma tfhe PATHS /usr/local/lib REQUIRED)
    find_path(TFHE_INCLUDE_DIR NAMES tfhe/tfhe.h PATHS /usr/local/include REQUIRED)
endif()

# for openFHE
find_package(openfhe QUIET)
if(NOT openfhe_FOUND)
    message(STATUS "openFHE not found locally. Fetching from GitHub...")
    FetchContent_Declare(
        openfhe
        GIT_REPOSITORY https://github.com/openfheorg/openfhe-development.git
        GIT_TAG v1.5.1
    )
    # OpenFHE-specific configuration flags to speed up your build time
    set(WITH_INTEL_HEXL ON CACHE BOOL "Use Intel HEXL acceleration if available" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "Disable OpenFHE native examples" FORCE)
    set(BUILD_BENCHMARKS OFF CACHE BOOL "Disable OpenFHE benchmarks" FORCE)
    set(BUILD_UNITTESTS OFF CACHE BOOL "Disable OpenFHE internal tests" FORCE)
    FetchContent_MakeAvailable(openfhe)
    # If built via FetchContent, these variables are set internally
    set(OPENFHE_INCLUDES_FLAT
        ${openfhe_SOURCE_DIR}/src/pke/include
        ${openfhe_SOURCE_DIR}/src/core/include
        ${openfhe_SOURCE_DIR}/src/binfhe/include
        ${openfhe_SOURCE_DIR}/third-party/cereal/include
        ${CMAKE_BINARY_DIR}/_deps/openfhe-build/src/core
        ${CMAKE_BINARY_DIR}/_deps/openfhe-build/src/pke)
else()
    # Use the package-provided include directories when OpenFHE is available on the system.
    set(OPENFHE_INCLUDES_FLAT ${OPENFHE_INCLUDE_DIRS})
endif()


# Add Linear Regression library
add_library(linear_regression_seal src/LinearRegression/LinearRegressionSeal.cpp)
target_include_directories(linear_regression_seal PUBLIC include/LinearRegression include)
target_link_libraries(linear_regression_seal PUBLIC SEAL::seal)

# Add Linear Regression HElib library
add_library(linear_regression_helib src/LinearRegression/LinearRegressionHelib.cpp)
target_include_directories(linear_regression_helib PUBLIC include/LinearRegression include)
target_link_libraries(linear_regression_helib PUBLIC helib)

# Add Decision Tree library
add_library(decision_tree_seal src/DecisionTree/DecisionTreeSeal.cpp)
target_include_directories(decision_tree_seal PUBLIC include/DecisionTree include)
target_link_libraries(decision_tree_seal PUBLIC SEAL::seal)

# Add Decision Tree HElib library
add_library(decision_tree_helib src/DecisionTree/DecisionTreeHelib.cpp)
target_include_directories(decision_tree_helib PUBLIC include/DecisionTree include)
target_link_libraries(decision_tree_helib PUBLIC helib)

# Add Decision Tree HElib Boolean library
add_library(decision_tree_helib_boolean src/DecisionTree/DecisionTreeHelibBoolean.cpp)
target_include_directories(decision_tree_helib_boolean PUBLIC include/DecisionTree include)
target_link_libraries(decision_tree_helib_boolean PUBLIC helib)

# Add Decision Tree TFHE library
add_library(decision_tree_tfhe src/DecisionTree/DecisionTreeTFHE.cpp src/DecisionTree/TFHEBackend.cpp)
target_include_directories(decision_tree_tfhe PUBLIC include/DecisionTree include ${TFHE_INCLUDE_DIR})
target_link_libraries(decision_tree_tfhe PUBLIC ${TFHE_LIBRARY})

# Add Linear Regression OpenFHE library
add_library(linear_regression_openfhe src/LinearRegression/LinearRegressionOpenFHE.cpp)
target_include_directories(linear_regression_openfhe PUBLIC include/LinearRegression include ${OPENFHE_INCLUDES_FLAT})
target_link_libraries(linear_regression_openfhe PUBLIC OPENFHEpke)

# Add Decision Tree OpenFHE Boolean library
add_library(decision_tree_openfhe_boolean src/DecisionTree/DecisionTreeOpenFHEBoolean.cpp)
target_include_directories(decision_tree_openfhe_boolean PUBLIC include/DecisionTree include ${OPENFHE_INCLUDES_FLAT})
target_link_libraries(decision_tree_openfhe_boolean PUBLIC OPENFHEpke)


# Add test executables
add_executable(test_lr_seal src/Tests/test_lr_seal.cpp)
target_link_libraries(test_lr_seal PRIVATE linear_regression_seal)

add_executable(test_dt_seal src/Tests/test_dt_seal.cpp)
target_link_libraries(test_dt_seal PRIVATE decision_tree_seal)

add_executable(test_lr_helib src/Tests/test_lr_helib.cpp)
target_link_libraries(test_lr_helib PRIVATE linear_regression_helib)

add_executable(test_dt_helib src/Tests/test_dt_helib.cpp)
target_link_libraries(test_dt_helib PRIVATE decision_tree_helib)

add_executable(test_dt_helib_boolean src/Tests/test_dt_helib_boolean.cpp)
target_link_libraries(test_dt_helib_boolean PRIVATE decision_tree_helib_boolean)

add_executable(test_dt_tfhe src/Tests/test_dt_tfhe.cpp)
target_link_libraries(test_dt_tfhe PRIVATE decision_tree_tfhe)

add_executable(test_lr_openfhe src/Tests/test_lr_openfhe.cpp)
target_link_libraries(test_lr_openfhe PRIVATE linear_regression_openfhe OPENFHEpke)

add_executable(test_dt_openfhe_boolean src/Tests/test_dt_openfhe_boolean.cpp)
target_link_libraries(test_dt_openfhe_boolean PRIVATE decision_tree_openfhe_boolean OPENFHEpke)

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
    decision_tree_helib_boolean
    decision_tree_tfhe
    linear_regression_openfhe
    decision_tree_openfhe_boolean
)

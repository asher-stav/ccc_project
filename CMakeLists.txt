cmake_minimum_required(VERSION 3.18)
project(ccc_he LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

find_package(SEAL REQUIRED)
find_package(helib REQUIRED)
find_library(TFHE_LIBRARY NAMES tfhe-spqlios-fma tfhe PATHS /usr/local/lib REQUIRED)
find_path(TFHE_INCLUDE_DIR NAMES tfhe/tfhe.h PATHS /usr/local/include REQUIRED)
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

# Add nlohmann/json for tree parsing
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
)
FetchContent_MakeAvailable(json)

pybind11_add_module(_ccc_he
    cpp/src/HEApproxOps.cpp
    cpp/src/SealBackend.cpp
    cpp/src/HelibBackend.cpp
    cpp/src/bindings.cpp
    cpp/src/tfhe/TFHEBackend.cpp
    cpp/src/tfhe/tfhe_bindings.cpp
    cpp/src/inference.cpp
)

target_include_directories(_ccc_he PRIVATE cpp/include ${TFHE_INCLUDE_DIR})
target_link_libraries(_ccc_he PRIVATE 
    SEAL::seal 
    helib 
    nlohmann_json::nlohmann_json
    ${TFHE_LIBRARY}
)

set_target_properties(_ccc_he PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/ccc_he"
)

configure_file(
    python/ccc_he/__init__.py
    "${CMAKE_BINARY_DIR}/python/ccc_he/__init__.py"
    COPYONLY
)

cmake_minimum_required(VERSION 3.14)
project(LinearRegressionServer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Microsoft SEAL (assuming it is installed on the system)
find_package(SEAL REQUIRED)

# Add our server library
add_library(linear_regression_seal src/LinearRegressionServer.cpp)
target_include_directories(linear_regression_seal PUBLIC include)
target_link_libraries(linear_regression_seal PUBLIC SEAL::seal)

# Add test executable
add_executable(test_linear_regression src/test_main.cpp)
target_link_libraries(test_linear_regression PRIVATE linear_regression_seal)

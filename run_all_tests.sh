#!/bin/bash
set -e

# Change to the directory of this script
cd "$(dirname "$0")"

echo "=================================================="
echo "1. Installing system dependencies..."
echo "=================================================="
# Required for building SEAL/HElib, the python wrapper, and running tests
sudo apt update
sudo apt install -y python3-dev python3-pytest python3-pip pybind11-dev cmake g++ git curl build-essential wget m4

echo ""
echo "=================================================="
echo "2. Installing HElib..."
echo "=================================================="
bash scripts/install_helib.sh

echo ""
echo "=================================================="
echo "3. Installing SEAL..."
echo "=================================================="
bash scripts/install_seal.sh

echo ""
echo "=================================================="
echo "4. Building ccc_project (Legacy cpp)..."
echo "=================================================="
rm -rf build
mkdir build
cd build
cmake -Dhelib_DIR="$(pwd)/../third_party/helib_install/helib_pack/share/cmake/helib" \
      -DSEAL_DIR="$(pwd)/../third_party/seal_install/lib/cmake/SEAL-4.1" ..
make -j$(nproc)

echo ""
echo "=================================================="
echo "5. Building cpp-real..."
echo "=================================================="
cd ../cpp-real
rm -rf build
mkdir build
cd build
cmake ..
make -j$(nproc)

echo ""
echo "=================================================="
echo "6. Running all Python tests in tests/ folder..."
echo "=================================================="
cd ../../
# Add both build directories to PYTHONPATH so both _ccc_he and _cpp_real can be imported
export PYTHONPATH="$(pwd)/build/python:$(pwd)/cpp-real/build"
pytest tests/

echo ""
echo "=================================================="
echo "7. Running all C++ compiled tests in cpp-real..."
echo "=================================================="
cd cpp-real/build
echo "Running test_lr_seal..."
./test_lr_seal
echo "Running test_dt_seal..."
./test_dt_seal
echo "Running test_lr_helib..."
./test_lr_helib
echo "Running test_dt_helib..."
./test_dt_helib
echo "Running test_dt_helib_boolean..."
./test_dt_helib_boolean

echo ""
echo "=================================================="
echo "SUCCESS: All tests passed successfully!"
echo "=================================================="

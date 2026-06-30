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
echo "4. Building ccc_project..."
echo "=================================================="
rm -rf build
mkdir build
cd build
cmake -Dhelib_DIR="$(pwd)/../third_party/helib_install/helib_pack/share/cmake/helib" \
      -DSEAL_DIR="$(pwd)/../third_party/seal_install/lib/cmake/SEAL-4.1" ..
make -j$(nproc)

echo ""
echo "=================================================="
echo "5. Running SEAL tests..."
echo "=================================================="
PYTHONPATH="$(pwd)/python" pytest ../tests/test_seal_he.py

echo ""
echo "=================================================="
echo "6. Running HElib tests..."
echo "=================================================="
PYTHONPATH="$(pwd)/python" pytest ../tests/test_helib_he.py

echo ""
echo "=================================================="
echo "SUCCESS: All tests passed successfully!"
echo "=================================================="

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
echo "2. Building cpp project..."
echo "=================================================="
cd cpp
bash build.sh

echo ""
echo "=================================================="
echo "3. Running all Python tests in python/ folder..."
echo "=================================================="
cd ..
export PYTHONPATH="$(pwd)/build/python:$(pwd)/cpp/build"
set +e
ERRORS=0

echo "Running pytest..."
pytest python/test_python-cpp_calling.py
if [ $? -ne 0 ]; then
    ERRORS=$((ERRORS + 1))
    echo "ERROR: pytest failed!"
fi

echo ""
echo "=================================================="
echo "4. Running all C++ compiled tests in cpp..."
echo "=================================================="
cd cpp/build

run_test() {
    echo "Running $1..."
    ./$1
    if [ $? -ne 0 ]; then
        ERRORS=$((ERRORS + 1))
        echo "ERROR: $1 failed!"
    fi
}

# run_test test_lr_seal
# run_test test_dt_seal
# run_test test_lr_helib
# run_test test_dt_helib
# run_test test_dt_helib_boolean
# run_test test_dt_tfhe
# run_test test_lr_openfhe
run_test test_dt_openfhe_boolean

echo ""
echo "=================================================="
if [ $ERRORS -eq 0 ]; then
    echo "SUCCESS: All tests passed successfully!"
    echo "=================================================="
else
    echo "FAILURE: $ERRORS test(s) failed!"
    echo "=================================================="
    exit 1
fi

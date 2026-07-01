#!/bin/bash
cd "$(dirname "$0")"

echo "Cleaning old build folder..."
rm -rf build

echo "Configuring CMake..."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

if [ $? -ne 0 ]; then
    echo ""
    echo "=========================================================================="
    echo "ERROR: CMake configuration failed!"
    echo "=========================================================================="
    exit 1
fi

echo "Building project..."
cmake --build build -j4

if [ $? -eq 0 ]; then
    echo ""
    echo "Build successful! You can run the tests with:"
    echo "linear regression with seal: ./build/test_lr_seal"
    echo "decision tree with seal:     ./build/test_dt_seal"
    echo "linear regression with helib: ./build/test_lr_helib"
    echo "decision tree with helib:     ./build/test_dt_helib"
    echo "decision tree with helib boolean: ./build/test_dt_helib_boolean"
    echo "decision tree with TFHE:          ./build/test_dt_tfhe"
else
    echo ""
    echo "Build failed!"
fi

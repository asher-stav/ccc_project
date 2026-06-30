#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_PREFIX="$PROJECT_ROOT/third_party/seal_install"
THIRD_PARTY="$PROJECT_ROOT/third_party"

mkdir -p "$THIRD_PARTY"
cd "$THIRD_PARTY"

echo "Installing SEAL to $INSTALL_PREFIX..."

if [ ! -d "SEAL" ]; then
    echo "Cloning SEAL..."
    git clone -b v4.1.1 https://github.com/microsoft/SEAL.git
    cd SEAL
else
    echo "SEAL already cloned..."
    cd SEAL
fi

mkdir -p build
cd build

echo "Configuring SEAL..."
cmake -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
      -DSEAL_USE_MSGSL=OFF \
      -DSEAL_USE_ZLIB=OFF \
      -DSEAL_USE_ZSTD=OFF \
      -DCMAKE_BUILD_TYPE=Release ..

echo "Building and installing SEAL..."
make -j$(nproc)
make install

echo "SEAL installed successfully!"

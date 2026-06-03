#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_PREFIX="$PROJECT_ROOT/third_party/helib_install"
THIRD_PARTY="$PROJECT_ROOT/third_party"

mkdir -p "$THIRD_PARTY"
cd "$THIRD_PARTY"

# Check if patchelf is installed. If not, download a prebuilt binary and add to PATH.
if ! command -v patchelf &> /dev/null; then
    echo "patchelf could not be found, downloading prebuilt binary..."
    if [ ! -d "$THIRD_PARTY/patchelf" ]; then
        mkdir -p "$THIRD_PARTY/patchelf"
        cd "$THIRD_PARTY/patchelf"
        wget -qO patchelf.tar.gz https://github.com/NixOS/patchelf/releases/download/0.18.0/patchelf-0.18.0-x86_64.tar.gz
        tar xzf patchelf.tar.gz
    fi
    export PATH="$THIRD_PARTY/patchelf/bin:$PATH"
fi

cd "$THIRD_PARTY"

echo "Installing HElib to $INSTALL_PREFIX..."

if [ ! -d "HElib" ]; then
    echo "Cloning HElib..."
    git clone https://github.com/homenc/HElib.git
    cd HElib
else
    echo "HElib already cloned, pulling latest..."
    cd HElib
    git pull
fi

mkdir -p build
cd build

echo "Configuring HElib..."
cmake -DPACKAGE_BUILD=ON \
      -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
      -DENABLE_THREADS=ON \
      -DCMAKE_BUILD_TYPE=Release ..

echo "Building and installing HElib..."
make -j$(nproc)
make install

echo "HElib installed successfully!"

# TFHE Installation & Compilation Guide

This guide covers cloning the official repository, configuring the build to leverage hardware-accelerated FMA instructions, and compiling the library.

---

## Phase 1: Obtain the Source Code

The TFHE library relies on a specific directory structure. Clone the `master` branch directly into your home directory, ensuring you pull any necessary submodules.

```bash
cd ~
git clone --recurse-submodules --branch=master https://github.com/tfhe/tfhe.git
cd tfhe
```

## Phase 2: Configure the Build Environment
TFHE uses CMake to generate its Makefiles. Because you have verified that your CPU supports AVX2 and FMA3 natively, you can explicitly instruct CMake to compile the high-performance SPQLIOS_FMA processor instead of the slower, portable C fallback.

Note: You must point CMake to the `src` directory, not the root directory.

```bash
# Create a dedicated build directory
mkdir build && cd build

# Configure CMake with Release optimizations and the FMA engine
cmake ../src -DENABLE_SPQLIOS_FMA=ON -DCMAKE_BUILD_TYPE=Release
```

## Phase 3: Compile and Install
Once CMake has successfully configured the build graph, compile the C++ source code. Since this is a standalone installation, we will install the resulting `.so` libraries and headers into your global `/usr/local/` system paths so your future projects can easily find them.

```bash
# Compile using 4 CPU cores
make -j4

# Install to the system (requires sudo)
sudo make install
```

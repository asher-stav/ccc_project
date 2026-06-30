# Environment Setup and Compilation Guide

This guide walks you through setting up a localized Python environment, installing global homomorphic encryption libraries (SEAL and HElib), and building the core project.

---

## Phase 1: Python & Environment Isolation

We use Conda to manage Python dependencies and ensure the correct `pybind11` and `CMake` headers align with the active Python binary.

```bash
# Create a dedicated environment with Python 3.13
conda create -n he_env python=3.13 pybind11 cmake -c conda-forge -y

# Activate the environment
conda activate he_env
```

## Phase 2: System Prerequisites
HElib relies heavily on GNU Multiple Precision Arithmetic (GMP) and the Number Theory Library (NTL). Install these dependencies along with essential build utilities globally:

```bash
sudo apt update
sudo apt install build-essential libgmp-dev libntl-dev git -y
```

## Phase 3: Building Third-Party Libraries
1. Microsoft SEAL
Clone, compile, and install Microsoft SEAL globally into /usr/local/:

```bash
cd ~
git clone https://github.com/microsoft/SEAL.git
cd SEAL

# Configure, build, and install
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
sudo cmake --install build
```
2. HElib
Clone, compile, and install HElib globally into /usr/local/:

```bash
cd ~
git clone https://github.com/homenc/HElib.git
cd HElib
mkdir build && cd build

# Configure, build, and install
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j4
sudo make install
```
## Phase 4: Compiling the Project Backend
Once all global dependencies are satisfied, initialize and build your custom workspace compilation tree.

```bash
cd ~/ccc_project
mkdir build && cd build
```

# Clear any stale artifacts and generate build targets
```bash
rm -rf *
cmake ..
make -j4
```
### Path Configuration
Before running Python scripts, point your environment's look-up path to the newly compiled shared object directory:

```bash
export PYTHONPATH="/path/to/ccc_project/build/python"
```
💡 Tip: You can now navigate to your script environment and run your tests successfully!

### Maintenance & Rebuild Workflows
Whenever modifying the native C++ source tree, use the following workflows inside the `build/` directory depending on the scope of the change:

### If you modified code inside an existing file:
No reconfiguration is necessary. Simply recompile the affected objects:

```bash
make -j4
```
### If you added a brand new C++ file or modified CMake configuration:
Force CMake to update its internal build graph before compiling:

```bash
cmake ..
make -j4
```

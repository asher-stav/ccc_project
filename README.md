# CCC Homomorphic Encryption Project

This repository contains the Microsoft SEAL integration for the project proposal:
homomorphic operations for privacy-preserving data analysis, with polynomial
approximations for operations that are not native to HE.

The current implementation focuses on Microsoft SEAL with CKKS. HElib can be
added later by implementing the same `HEBackend` interface.

## Implemented Layers

- `SealBackend`: Microsoft SEAL CKKS backend.
- `HEBackend`: backend-neutral encrypted vector interface.
- `HEApproxOps`: reusable polynomial approximations over encrypted values.
- `ccc_he.SealHE`: Python API using pybind11.

## Supported Operations

- Encrypt/decrypt vectors of doubles.
- Addition, subtraction, multiplication.
- Plaintext addition/subtraction/multiplication.
- CKKS slot rotation and slot summation.
- Polynomial evaluation.
- Approximate reciprocal/division.
- Approximate logarithm.
- Approximate sigmoid/comparison.
- Approximate entropy.
- Approximate information gain.

## Important Approximation Notes

The advanced operations are polynomial approximations. They are not exact:

- `divide(a, b)` computes `a * reciprocal_approx(b)`.
- `compare_greater(a, b)` returns a soft value near 0 or 1, not a Boolean.
- `log(x)` uses a low-degree approximation around `x = 1`.
- `entropy(...)` uses the approximate logarithm.

Inputs should be normalized into the documented ranges before use. For example,
probabilities should stay away from zero before calling `log` or `entropy`.

## Dependencies

Install:

- CMake 3.18+
- C++17 compiler
- Microsoft SEAL
- pybind11
- Python development headers
- pytest, for tests

## Quick Install And Test

Run the setup script:

```bash
./installations.sh
```

Or run the commands manually:

```bash

python3 -m pip install --user -r requirements.txt

cd /tmp

git clone https://github.com/microsoft/SEAL.git

cd SEAL

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build -j

sudo cmake --install build


cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build -j

PYTHONPATH=build/python python3 -c "from ccc_he import SealHE; print(SealHE().slot_count)"

PYTHONPATH=build/python python3 -m pytest -q
```

On Ubuntu-like systems, pybind11 can often be installed with:

```bash
python3 -m pip install pybind11 pytest
```

Microsoft SEAL can be installed from source:

```bash
git clone https://github.com/microsoft/SEAL.git
cmake -S SEAL -B SEAL/build -DCMAKE_BUILD_TYPE=Release
cmake --build SEAL/build
sudo cmake --install SEAL/build
```

If SEAL is installed in a non-standard prefix, pass it to CMake:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/seal/install
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The extension module is emitted under:

```text
build/python/ccc_he/
```

Use it with:

```bash
PYTHONPATH=build/python python3 -c "from ccc_he import SealHE; print(SealHE().slot_count)"
```

## Run Tests

```bash
PYTHONPATH=build/python pytest -q
```

## Example

```python
from ccc_he import SealHE

he = SealHE()

x = he.encrypt([0.2, 0.4, 0.6])
y = he.encrypt([0.1, 0.2, 0.3])

z = he.add(x, y)
print(he.decrypt(z))

p0 = he.encrypt([0.5])
p1 = he.encrypt([0.5])
print(he.decrypt(he.entropy([p0, p1])))
```

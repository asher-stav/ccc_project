# CCC Homomorphic Encryption Project

This repository provides an environment for evaluating and benchmarking Privacy-Preserving Machine Learning (PPML) models over Homomorphic Encryption (HE). 

The project supports inference for **Logistic Regression** and **Decision Trees** across multiple state-of-the-art HE libraries, including:
- **Microsoft SEAL** (CKKS Scheme)
- **HElib** (CKKS and BGV Schemes)
- **TFHE** (Fully Homomorphic Encryption over the Torus)

## Explicit Client-Server Architecture

A core feature of this project is its strict adherence to a real-world **Client-Server model**. To accurately benchmark inference timings, the PyBind11 Python wrappers (`_cpp_real`) explicitly separate the cryptographic operations from the inference computation.

1. **Client** locally encrypts the plaintext features into library-specific ciphertexts.
2. **Server** evaluates the encrypted machine learning model on the ciphertexts without ever decrypting them.
3. **Client** receives the encrypted inference result and decrypts it locally.

By separating these steps, our benchmarking scripts can isolate and measure pure server inference time without the overhead of encryption and decryption.

## Supported Models & Wrappers

The C++ backend provides several PyBind11 wrappers that encapsulate the Client-Server context:

### Logistic Regression
- `LRSealWrapper`: Logistic Regression using SEAL (CKKS).
- `LRHelibWrapper`: Logistic Regression using HElib (CKKS).

### Decision Trees
- `DTSealWrapper`: Decision Tree using SEAL (CKKS).
- `DTHelibWrapper`: Decision Tree using HElib (CKKS).
- `DTHelibBooleanWrapper`: Decision Tree using HElib (BGV - Boolean logic).
- `DTTFHEWrapper`: Decision Tree using TFHE (Boolean logic).

## Dependencies

- **CMake** 3.18+
- **C++17** compiler
- **Microsoft SEAL**
- **HElib**
- **TFHE** (Backend)
- System dependencies: `libgmp-dev`, `libntl-dev`, `pybind11-dev`
- **Python 3** with `pybind11`, `pandas`, `numpy`, `scikit-learn`
- **pytest** (for testing)

The python dependencies can be installed with:
```bash
pip install -r requirements.txt
```

The system dependencies can be installed by running:
```bash
./dependencies.sh
```
This script also installs the python dependencies.

## Build Instructions

To build the C++ core and the Python PyBind11 module:

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

The compiled Python module `_cpp_real.so` will be available in the `cpp/build/` directory (which the python scripts automatically append to their path).

## Benchmarking

The project includes an extensive benchmarking suite to evaluate the initialization, encryption, inference, and decryption times of the different HE libraries.

There are two separate benchmark suites: one for the linear regression models, and one for the decision tree models. Each benchmark first loads and preprocesses a task specific medical dataset to evaluate the models on.

The linear regressions are evaluated on a medical cost prediction dataset which can be found at: [https://www.kaggle.com/datasets/hetmengar/medical-insurance-cost-prediction](https://www.kaggle.com/datasets/hetmengar/medical-insurance-cost-prediction).

The decision trees are evaluated on a heart attack risk prediction dataset which can be found at: [https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset).



To run the linear regression suite run:
```bash
cd python
python3 benchmark_lr.py
```

To run the decision tree suite run:
```bash
cd python
python3 benchmark_dt.py
```

The results are printed to the console and logged to `benchmark_lr.log` and `benchmark_dt.log`. The results will also be exported to `python/results/` with two CSV files: `linear_regression.csv` and `decision_tree.csv`.

You can also run the tests using the `run_benchmark.sh` script. The script runs both linear regression and decision tree benchmarks.

## Running Tests

You can run the full suite of C++ and Python tests using the provided bash script:

```bash
./run_all_tests.sh
```

Alternatively, to run just the Python bindings tests:
```bash
python3 -m pytest python/test_python-cpp_calling.py -v
```

### Example Usage

Here is a simple example demonstrating the explicit Client-Server separation when running Logistic Regression using Microsoft SEAL.

```python
import _cpp_real

# Initialize wrapper (simulates Client & Server context)
wrapper = _cpp_real.LRSealWrapper()

features = [1.5, 2.5, 3.5, 4.5]
weights = [0.1, 0.2, 0.3, 0.4]
bias = 1.0

# 1. Client Encrypts Data
enc_features = wrapper.encrypt(features)

# 2. Server Evaluates Encrypted Data
enc_result = wrapper.predict(enc_features, weights, bias)

# 3. Client Decrypts Results
result = wrapper.decrypt(enc_result)

print("Expected Inference Result: 4.5")
print("Decrypted Inference Result:", result[0])
```

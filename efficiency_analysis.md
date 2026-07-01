# Efficiency Analysis of HE Inference Models

This document provides a theoretical comparison of the Homomorphic Encryption (HE) models implemented in this project in terms of CPU instructions and memory footprint. This analysis is based on the configurations present in `cpp-real/src/bindings.cpp` and the theoretical complexities of the underlying HE schemes (CKKS and BGV) provided by Microsoft SEAL and HElib.

## Logistic Regression (LR)

Logistic Regression involves computing the dot product between the encrypted feature vector and the plaintext weights, followed by an addition of the bias term.

### 1. `LRSealWrapper` (SEAL - CKKS)
- **Configuration:** `poly_modulus_degree = 8192`, `coeff_modulus` bits = [60, 40, 40, 60] (total 200 bits).
- **Memory Footprint:** 
  - A single ciphertext in SEAL consists of two polynomials.
  - Size $\approx 2 \times 8192 \times \frac{200}{8}$ bytes $\approx 409$ KB per ciphertext.
- **CPU Instructions:**
  - **Inference (Dot Product):** CKKS allows SIMD operations. The encrypted feature vector is multiplied by plaintext weights (Ciphertext-Plaintext multiplication) and rotated/summed to get the inner product. 
  - Evaluating dot product of size $N$ requires $N$ scalar multiplications and $\log(N)$ rotations. Since weights are plaintext, it leverages highly efficient Ctxt-Ptxt multiplications.
  - Number Field Sieve (NTT) transforms are $O(d \log d)$ where $d=8192$.
- **Efficiency:** Very fast due to SEAL's highly optimized NTT implementation and moderate modulus degree. Memory is minimal for HE standards.

### 2. `LRHelibWrapper` (HElib - CKKS)
- **Configuration:** $m = 16384$ (yields $\phi(m) = 8192$), `bits = 119`, precision = 40.
- **Memory Footprint:**
  - HElib uses double-CRT representation. Ciphertext sizes are roughly similar to SEAL but HElib's internal data structures often introduce some overhead.
  - Size is approximately $\approx 250 - 350$ KB.
- **CPU Instructions:**
  - Similar SIMD operations to SEAL. However, HElib's implementation of CKKS might carry more overhead in key switching and automorphisms compared to SEAL.
  - CPU instructions scale as $O(d \log d)$ for polynomial multiplications.
- **Efficiency:** Slightly slower than SEAL in practice for standard CKKS operations due to differences in low-level optimizations.

---

## Decision Trees (DT)

Decision Tree inference requires evaluating the path for each leaf node. In HE, you cannot perform conditional branching. Instead, you evaluate the indicator function (e.g., $1$ if True, $0$ if False) for all branches and compute a sum of leaf values weighted by the path indicators.

### 3. `DTSealWrapper` (SEAL - CKKS)
- **Configuration:** `poly_modulus_degree = 16384`, `coeff_modulus` bits = [60, 40, 40, 40, 40, 40, 40, 40, 60] (total 400 bits).
- **Memory Footprint:**
  - Due to the large multiplicative depth required for evaluating the tree (products of path indicators), a much larger `coeff_modulus` is required.
  - Size $\approx 2 \times 16384 \times \frac{400}{8}$ bytes $\approx 1.63$ MB per ciphertext.
  - This model creates an array of ciphertexts (one per feature), leading to memory scaling linearly with the number of features.
- **CPU Instructions:**
  - Requires many Ciphertext-Ciphertext (Ctxt-Ctxt) multiplications to compute the path indicators.
  - Each Ctxt-Ctxt multiplication is expensive ($O(d \log d)$ with larger $d$) and requires **Relinearization**, which involves large key-switching matrices and consumes significant CPU cycles.
- **Efficiency:** High memory overhead and high CPU usage due to the necessity of polynomial multiplications for boolean-like logic in CKKS.

### 4. `DTHelibWrapper` (HElib - CKKS)
- **Configuration:** $m = 65536$ (yields $\phi(m) = 32768$), `bits = 600`.
- **Memory Footprint:**
  - Massively larger context to support the depth of tree evaluation.
  - Size $\approx 2 \times 32768 \times \frac{600}{8}$ bytes $\approx 4.9$ MB per ciphertext.
- **CPU Instructions:**
  - Similar Ctxt-Ctxt multiplication logic as SEAL but with a much larger polynomial ring. 
  - Computations are theoretically $O(d \log d)$ but with $d=32768$, each multiplication takes significantly more CPU cycles than `DTSealWrapper`.
- **Efficiency:** The least efficient model in terms of memory and CPU instructions among the CKKS implementations. 

### 5. `DTHelibBooleanWrapper` (HElib - BGV)
- **Configuration:** $m = 21845$, $p = 2$ (Boolean logic), $bits = 300$.
- **Memory Footprint:**
  - Instead of encoding features as real numbers, each feature is expanded into its binary representation (e.g., 8 bits = 8 ciphertexts).
  - Ciphertext size $\approx 2 \times 16384 \times \frac{300}{8}$ bytes $\approx 1.2$ MB. 
  - But for $F$ features with $B$ bits, you need $F \times B$ ciphertexts, multiplying the footprint by a factor of 8 to 16.
- **CPU Instructions:**
  - Evaluates comparisons directly using Boolean circuits (AND, XOR, NOT gates).
  - While it requires more ciphertexts, the BGV modulo 2 operations avoid the need for deep arithmetic depth (no need to compute $x - t$ for numerical comparison, but rather a digital circuit).
  - Ctxt-Ctxt multiplications are still required for the AND gates in the boolean circuits.
- **Efficiency:** High memory footprint due to bitwise encryption. However, CPU instructions might be highly parallelizable. In practice, evaluating deep boolean circuits can be slow depending on the tree depth, but it is exact (no precision loss unlike CKKS).

### 6. `DTTFHEWrapper` (TFHE - LWE)
- **Configuration:** 110-bit security, using SPQLIOS FMA acceleration.
- **Memory Footprint:**
  - Encrypts individual bits into LWE samples. An LWE ciphertext is extremely lightweight (a few KB).
  - An 8-bit integer takes only a few dozen KBs, making TFHE the most memory-efficient model for bitwise data in this project.
- **CPU Instructions:**
  - Executes gates (MUX, XNOR, AND) using fast Gate Bootstrapping.
  - Each gate takes roughly ~10-20ms. Since comparisons are evaluated sequentially across the bits of the features, latency grows linearly with bit width and tree depth.
- **Efficiency:** Very low memory footprint and high precision. Inference latency can be relatively high for complex paths since each boolean logic gate natively triggers a bootstrapping operation, but operations are highly predictable.

## Summary Table

| Model | Scheme | Poly Degree | Ctxt Size | Computation Complexity | Memory Overhead |
|-------|--------|-------------|-----------|------------------------|-----------------|
| `LRSeal` | CKKS | 8192 | ~409 KB | Low (SIMD Dot Product) | Low |
| `LRHelib` | CKKS | ~8192 | ~350 KB | Low (SIMD Dot Product) | Low |
| `DTSeal` | CKKS | 16384 | ~1.6 MB | High (Relin & Ctxt-Ctxt Mults) | Medium |
| `DTHelib` | CKKS | ~32768 | ~4.9 MB | Very High | High |
| `DTHelibBoolean`| BGV | ~16384 | ~1.2 MB x Bits | Medium-High (Boolean Circuits) | Very High |
| `DTTFHE` | LWE | N/A | ~2 KB x Bits | Medium-High (Gate Bootstrapping) | Very Low |

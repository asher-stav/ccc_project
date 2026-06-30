import ccc_he
import time

def main():
    print("Initializing TFHE Backend (generating keys)...")
    # Initialize with default lambda=110
    tfhe = ccc_he.TFHEBackend(110)

    # Simulated Decision Node: 
    # if (feature >= threshold) return left_leaf else return right_leaf
    feature_val = 15
    threshold_val = 10
    left_val = 1   # e.g., Classification A
    right_val = 0  # e.g., Classification B
    bit_size = 8

    print(f"\n--- Plaintext Logic ---")
    print(f"Node condition: Is Feature ({feature_val}) >= Threshold ({threshold_val})?")
    print(f"If True -> {left_val} | If False -> {right_val}")

    # 1. Encrypt the data
    print("\n--- Encrypting Inputs ---")
    enc_start = time.time()
    
    enc_feature = tfhe.encrypt(feature_val, bit_size)
    enc_threshold = tfhe.encrypt(threshold_val, bit_size)
    enc_left = tfhe.encrypt(left_val, bit_size)
    enc_right = tfhe.encrypt(right_val, bit_size)
    
    print(f"Encryption completed in {time.time() - enc_start:.4f} seconds")

    # 2. Oblivious Evaluation (Cloud Execution)
    print("\n--- Evaluating Homomorphic Tree Node ---")
    eval_start = time.time()
    
    print("1/2: Running ripple-carry GTE comparator...")
    condition_bit = tfhe.compare_gte(enc_feature, enc_threshold)

    print("2/2: Running homomorphic MUX gate...")
    final_result_encrypted = tfhe.mux(condition_bit, enc_left, enc_right)
    
    print(f"Oblivious evaluation completed in {time.time() - eval_start:.4f} seconds")

    # 3. Decrypt and Verify
    print("\n--- Decrypting Result ---")
    decrypted_result = tfhe.decrypt(final_result_encrypted)
    print(f"Final Decrypted Result: {decrypted_result}")

    # Sanity Check
    expected_result = left_val if feature_val >= threshold_val else right_val
    if decrypted_result == expected_result:
        print("\nSUCCESS! The oblivious tree node evaluated perfectly.")
    else:
        print(f"\nERROR: Expected {expected_result} but got {decrypted_result}.")

if __name__ == "__main__":
    main()
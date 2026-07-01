import ccc_he
import time

def main():
    print("=" * 60)
    print("Initializing TFHE Backend & Generating Cryptographic Keys...")
    print("=" * 60)
    # Initialize with default 110-bit security level parameters
    tfhe = ccc_he.TFHEBackend(110)
    
    # -------------------------------------------------------------------------
    # The C++ mock tree structure built in build_mock_tree() is:
    #             [Feature 0 >= 10]
    #               /            \
    #       [Feature 1 >= 5]    (Leaf: 0)
    #          /        \
    #      (Leaf: 1)  (Leaf: 2)
    # -------------------------------------------------------------------------
    
    # Let's test a sample feature vector that should trace down to Leaf 1
    # Feature 0 = 12 (12 >= 10 is True  -> branches Left)
    # Feature 1 = 6  (6 >= 5 is True    -> branches Left -> returns Leaf 1)
    features_to_test = [12, 6]
    bit_size = 8
    expected_plaintext_result = 1

    print(f"\n[Client] Plaintext input feature vector: {features_to_test}")
    print(f"[Client] Running {bit_size}-bit integer quantization.")
    
    # 1. Encrypt the features array
    print("\n" + "-" * 40)
    print("Step 1: Encrypting Input Features...")
    print("-" * 40)
    enc_start = time.time()
    
    encrypted_features = []
    for i, val in enumerate(features_to_test):
        print(f" -> Encrypting Feature {i}: {val}")
        enc_bits = tfhe.encrypt(val, bit_size)
        encrypted_features.append(enc_bits)
        
    print(f"[*] Encryption completed in {time.time() - enc_start:.4f} seconds.")

    # 2. Evaluate the Tree Obliviously
    print("\n" + "-" * 40)
    print("Step 2: Evaluating Full Homomorphic Tree Inference (Cloud side)...")
    print("-" * 40)
    print("[!] Computing all paths, comparisons, and MUX operations simultaneously...")
    
    eval_start = time.time()
    # Invoke the recursive tree inference engine we wired through your PyTFHEBackend wrapper
    encrypted_result = tfhe.inference_tree(encrypted_features, bit_size)
    eval_duration = time.time() - eval_start
    
    print(f"[*] Oblivious tree execution finished in {eval_duration:.4f} seconds.")

    # 3. Decrypt and Verify results
    print("\n" + "-" * 40)
    print("Step 3: Decrypting and Verifying Result...")
    print("-" * 40)
    
    dec_start = time.time()
    decrypted_val = tfhe.decrypt(encrypted_result)
    
    print(f"[*] Decryption completed in {time.time() - dec_start:.6f} seconds.")
    print(f"\nFinal Tree Inference Output: {decrypted_val}")
    print(f"Expected Plaintext Result:    {expected_plaintext_result}")
    
    if decrypted_val == expected_plaintext_result:
        print("\n[SUCCESS] Homomorphic tree evaluation matches plaintext logic perfectly!")
    else:
        print("\n[FAILURE] Mismatch detected between encrypted output and plaintext execution.")
    print("=" * 60)

if __name__ == "__main__":
    main()
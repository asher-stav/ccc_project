import ccc_he
import json

def main():
    tfhe = ccc_he.TFHEBackend(110)

    # Define a completely custom tree structure natively in Python dictionaries
    custom_tree = {
        "is_leaf": False,
        "feature_idx": 0,
        "threshold": 15,
        "left": {
            "is_leaf": True,
            "leaf_value": 99
        },
        "right": {
            "is_leaf": False,
            "feature_idx": 1,
            "threshold": 8,
            "left": {"is_leaf": True, "leaf_value": 50},
            "right": {"is_leaf": True, "leaf_value": 12}
        }
    }

    # Serialize to JSON string layout representation
    tree_json_string = json.dumps(custom_tree)

    print("\n[Client] Uploading tree architecture into Server FHE memory...")
    tfhe.load_tree(tree_json_string)
    print("[Server] Tree saved in persistent context memory successfully.")

    # Now run an inference verification pass
    # Features: F0 = 20 (>=15 is True -> goes Left -> expects Leaf value 99)
    features = [20, 4]
    bit_size = 8

    enc_features = [tfhe.encrypt(f, bit_size) for f in features]
    
    print("\n[Server] Evaluating dynamic query over memory-resident tree topology...")
    enc_res = tfhe.inference_tree(enc_features, bit_size)
    
    print(f"Decrypted Result: {tfhe.decrypt(enc_res)} (Expected: 99)")

if __name__ == "__main__":
    main()
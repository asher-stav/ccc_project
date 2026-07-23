#include "DecisionTreeTFHE.hpp"
#include "TFHEBackend.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <algorithm>

using namespace ccc;
using namespace std;

// Recursively evaluate standard (hard) decision tree for ground truth comparison
int evaluate_hard_tree(int node_idx, const vector<TreeNode>& tree, const vector<double>& features) {
    const auto& node = tree[node_idx];
    if (node.type == NodeType::LEAF) {
        return node.leaf_class;
    }
    
    bool condition;
    if (node.type == NodeType::GREATER_THAN) {
        condition = features[node.feature_index] >= node.threshold_or_target;
    } else {
        condition = features[node.feature_index] == node.threshold_or_target;
    }
    
    // GreaterThan True is right_child, False is left_child 
    // Wait, let's look at DecisionTreeTFHE.cpp:
    // homomorphic_mux(condition, right_result, left_result)
    // So condition == True returns right_result
    if (condition) {
        return evaluate_hard_tree(node.right_child, tree, features);
    } else {
        return evaluate_hard_tree(node.left_child, tree, features);
    }
}

void run_test(const string& test_name, const vector<TreeNode>& tree, const vector<double>& input,
              std::shared_ptr<ccc::tfhe::TFHEBackend> backend, const vector<vector<double>>& leaf_classes) 
{
    cout << "\n--------------------------------------------------" << endl;
    cout << "Running test: " << test_name << endl;
    
    int expected_hard_leaf_idx = evaluate_hard_tree(0, tree, input);
    
    // Find expected class from leaf_classes
    const auto& leaf_probs = leaf_classes[expected_hard_leaf_idx];
    auto max_it = std::max_element(leaf_probs.begin(), leaf_probs.end());
    int expected_class = std::distance(leaf_probs.begin(), max_it);

    // Run Homomorphic Encryption Server
    DecisionTreeTFHE server(backend.get()->get_cloud_key(), tree, 20); // 20 bits

    // Client Encrypts Features
    vector<ccc::tfhe::EncBitsPtr> encrypted_features;
    for(double val : input) {
        long int_val = static_cast<long>(val);
        encrypted_features.push_back(backend->encrypt_integer(int_val, 20));
    }

    // Server Evaluation
    auto encrypted_result = server.predict(encrypted_features, leaf_classes);

    // Client Decrypts result
    int32_t decrypted_class = backend->decrypt_integer(encrypted_result);

    cout << "Expected Class: " << expected_class << endl;
    cout << "Decrypted Class: " << decrypted_class << endl;

    if (decrypted_class == expected_class) {
        cout << "[PASS] Test passed successfully." << endl;
    } else {
        cout << "[FAIL] Test failed!" << endl;
        assert(false);
    }
}

int main() {
    try {
        cout << "Initializing TFHE Backend..." << endl;
        auto backend = std::make_shared<ccc::tfhe::TFHEBackend>(128);
        
        vector<vector<double>> leaf_classes = {
            {1.0, 0.0, 0.0, 0.0}, // class 0
            {0.0, 1.0, 0.0, 0.0}, // class 1
            {0.0, 0.0, 1.0, 0.0}, // class 2
            {0.0, 0.0, 0.0, 1.0}  // class 3
        };

        // Simple Tree setup:
        //        feat0 >= 1000000 (Node 0)
        //          /      \
        //    feat1 == 500000    Leaf 0
        //   (Node 1)       (Node 2)
        //    /     \
        // Leaf 1   Leaf 2
        //(Node 3)  (Node 4)

        vector<TreeNode> tree = {
            TreeNode::GreaterThan(0, 1000000.0, 1, 2),
            TreeNode::EqualTo(1, 500000.0, 3, 4),
            TreeNode::Leaf(0), // True for feat0 >= 1000000
            TreeNode::Leaf(1), // False for feat1 == 500000
            TreeNode::Leaf(2)  // True for feat1 == 500000
        };
        
        run_test("Path to Leaf 0 (Right branch at root)", tree, {1000001.0, 0.0}, backend, leaf_classes);
        run_test("Path to Leaf 1 (Left branch, then Left branch)", tree, {500000.0, 0.0}, backend, leaf_classes);
        run_test("Path to Leaf 2 (Left branch, then Right branch)", tree, {500000.0, 500000.0}, backend, leaf_classes);

    } catch (const exception& e) {
        cerr << "Exception caught: " << e.what() << endl;
        return 1;
    }

    cout << "\nAll TFHE decision tree tests completed successfully!" << endl;
    return 0;
}

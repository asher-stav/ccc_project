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
        condition = features[node.feature_index] > node.threshold_or_target;
    } else {
        condition = features[node.feature_index] == node.threshold_or_target;
    }

    // if the condition is met, proceed right
    if (condition) {
        return evaluate_hard_tree(node.right_child, tree, features);
    } else {
        return evaluate_hard_tree(node.left_child, tree, features);
    }
}

bool run_test(const string& test_name, const vector<TreeNode>& tree, const vector<double>& input,
              std::shared_ptr<ccc::tfhe::TFHEBackend> backend) 
{
    cout << "\n--------------------------------------------------" << endl;
    cout << "Running test: " << test_name << endl;
    
    int expected_hard_class = evaluate_hard_tree(0, tree, input);
    
    DecisionTreeTFHE server(backend.get()->get_cloud_key(), tree, 20);

    vector<ccc::tfhe::EncBitsPtr> encrypted_features;
    for(double val : input) {
        long int_val = static_cast<long>(val);
        encrypted_features.push_back(backend->encrypt_integer(int_val, 20));
    }

    auto encrypted_result = server.predict(encrypted_features);

    int32_t decrypted_class = backend->decrypt_integer(encrypted_result);

    cout << "Expected Class: " << expected_hard_class << endl;
    cout << "Decrypted Class: " << decrypted_class << endl;

    if (decrypted_class == expected_hard_class) {
        cout << "[PASS] Test passed successfully." << endl;
        return true;
    } else {
        cout << "[FAIL] Test failed!" << endl;
        return false;
    }
}

int main() {
    cout << "Initializing TFHE Backend..." << endl;

    int failed_suites = 0;
    
    auto backend = std::make_shared<ccc::tfhe::TFHEBackend>(128);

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
    
    if (!run_test("Path to Leaf 0 (Right branch at root)", tree, {1000001.0, 0.0}, backend)) failed_suites++;
    if (!run_test("Path to Leaf 1 (Left branch, then Left branch)", tree, {500000.0, 0.0}, backend)) failed_suites++;
    if (!run_test("Path to Leaf 2 (Left branch, then Right branch)", tree, {500000.0, 500000.0}, backend)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}

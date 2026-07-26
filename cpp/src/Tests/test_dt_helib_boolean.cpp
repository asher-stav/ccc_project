#include "DecisionTreeHelibBoolean.hpp"
#include <helib/helib.h>
#include <iostream>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

using namespace std;
using namespace ccc;

// Finds index of max value in a vector
int argmax(const vector<double>& vec) {
    auto max_it = max_element(vec.begin(), vec.end());
    return distance(vec.begin(), max_it);
}

// ---------------------------------------------------------
// HARD TREE LOGIC: Standard C++ Unencrypted If/Else Logic
// ---------------------------------------------------------
int evaluate_hard_tree(int node_idx, const vector<TreeNode>& tree, const vector<double>& input) {
    const auto& node = tree[node_idx];
    if (node.type == NodeType::LEAF) {
        return node.leaf_class;
    }
    
    bool condition = false;
    if (node.type == NodeType::GREATER_THAN) {
        condition = (input[node.feature_index] > node.threshold_or_target);
    } else {
        // We use a small epsilon for equality to prevent float precision issues
        condition = (abs(input[node.feature_index] - node.threshold_or_target) < 0.001);
    }
    
    // if the condition is met, proceed right
    if (condition) {
        return evaluate_hard_tree(node.right_child, tree, input);
    } else {
        return evaluate_hard_tree(node.left_child, tree, input);
    }
}

bool run_test(const string& test_name, const vector<double>& input, 
              DecisionTreeHelibBoolean& server, const vector<TreeNode>& tree, 
              const helib::Context& context, const helib::PubKey& public_key, const helib::SecKey& secret_key,
              int num_classes) 
{
    cout << "\n--------------------------------------------------" << endl;
    cout << "Running test: " << test_name << endl;
    cout << "Input features: [";
    for (size_t i = 0; i < input.size(); ++i) {
        cout << input[i] << (i < input.size() - 1 ? ", " : "");
    }
    cout << "]" << endl;

    int expected_hard_class = evaluate_hard_tree(0, tree, input);

    vector<vector<helib::Ctxt>> encrypted_input_bits;
    int num_bits = 20;
    for (double val : input) {
        long int_val = static_cast<long>(val);
        vector<helib::Ctxt> feature_bits;
        for (int i = 0; i < num_bits; ++i) {
            long bit_val = (int_val >> i) & 1;
            std::vector<long> vec(context.getEA().size(), bit_val);
            helib::Ptxt<helib::BGV> pt(context, vec);
            helib::Ctxt ct(public_key);
            public_key.Encrypt(ct, pt);
            feature_bits.push_back(ct);
        }
        encrypted_input_bits.push_back(feature_bits);
    }

    helib::Ctxt result_ct = encrypted_input_bits[0][0]; // dummy initialization
    try {
        result_ct = server.predict(encrypted_input_bits);
    } catch (const std::exception& e) {
        cout << "[ERROR] Exception caught during prediction: " << e.what() << endl;
        return false;
    }

    helib::Ptxt<helib::BGV> result_pt(context);
    secret_key.Decrypt(result_pt, result_ct);

    // Slice decoded result to classes amount
    vector<double> predicted_probs;
    for (size_t i = 0; i < num_classes; ++i) {
        long val = static_cast<long>(result_pt[i]);
        predicted_probs.push_back(static_cast<double>(val));
    }

    // The predicted class is the argmax of the decrypted vector
    int predicted_class = argmax(predicted_probs);

    cout << "Expected Class (Hard C++ Tree): " << expected_hard_class << endl;
    cout << "Predicted Class (HE Soft Tree): " << predicted_class << " (Highest probability: " << predicted_probs[predicted_class] * 100.0 << "%)" << endl;

    if (predicted_class == expected_hard_class) {
        cout << "[SUCCESS] The Homomorphic Soft Tree perfectly matched the Unencrypted Hard Tree!" << endl;
        return true;
    } else {
        cout << "[FAILED] The HE Tree diverged from the Hard Tree logic." << endl;
        return false;
    }
}

int main() {
    cout << "Setting up HElib parameters for Decision Tree (BGV Mode)..." << endl;
    
    int failed_suites = 0;

    long m;
    long num_bits = 20;
    long k = 128; // Security parameter
    long tree_depth = 4; // For the second test suite
    long p = 2;
    long r = 1;
    long bits; 
    long c = 2;

    int d_total = std::ceil(std::log2(num_bits)) + 1 + tree_depth;
    bits = 120 + d_total * 35; // Rough estimate for bits based on depth and number of bits
    m = helib::FindM(k, bits, c, p, 1, 0, 0, true);
    
    helib::Context context = helib::ContextBuilder<helib::BGV>()
        .m(m)
        .p(p)
        .r(r)
        .bits(bits)
        .c(c)
        .build();

    helib::SecKey secret_key(context);
    secret_key.GenSecKey();
    helib::addSome1DMatrices(secret_key);
    
    const helib::PubKey& public_key = secret_key;

    // ==========================================
    // TREE 1: Depth 2 (3 decision nodes, 4 leaves)
    // ==========================================
    cout << "\n==================================================" << endl;
    cout << "   TEST SUITE 1: DEPTH 2 TREE" << endl;
    cout << "==================================================" << endl;

    vector<TreeNode> tree1 = {
        TreeNode::GreaterThan(0, 10000.0, 1, 2),
        TreeNode::EqualTo(1, 5000.0, 3, 4),
        TreeNode::EqualTo(1, 20000.0, 5, 6),
        TreeNode::Leaf(0),
        TreeNode::Leaf(1),
        TreeNode::Leaf(2),
        TreeNode::Leaf(3)
    };

    int classes_num = 4;
    DecisionTreeHelibBoolean server1(context, tree1, classes_num, num_bits);

    if (!run_test("Right Branch, Right Sub-branch", {15000.0, 20000.0}, server1, tree1, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Left Branch, Left Sub-branch", {8000.0, 5000.0}, server1, tree1, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Right Branch, Left Sub-branch (Not Equal)", {15000.0, 12000.0}, server1, tree1, context, public_key, secret_key, classes_num)) failed_suites++;


    // ==========================================
    // TREE 2: Depth 4 (15 decision nodes, 16 leaves)
    // ==========================================
    cout << "\n\n==================================================" << endl;
    cout << "   TEST SUITE 2: DEPTH 4 FULL TREE (31 NODES)" << endl;
    cout << "==================================================" << endl;

    vector<TreeNode> tree2(31);
    for (int i = 0; i < 15; ++i) {
        if (i % 2 == 0) {
            tree2[i] = TreeNode::GreaterThan(i % 2, 1000.0 * (i+1), 2*i + 1, 2*i + 2);
        } else {
            tree2[i] = TreeNode::EqualTo(i % 2, 2000.0 * (i+1), 2*i + 1, 2*i + 2);
        }
    }
    for (int i = 15; i < 31; ++i) {
        tree2[i] = TreeNode::Leaf(i - 15);
    }

    classes_num = 16;
    DecisionTreeHelibBoolean server2(context, tree2, classes_num, num_bits);

    if (!run_test("Depth 4 - Path 1", {25000.0, 25000.0}, server2, tree2, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Depth 4 - Path 2", {5000.0, 15000.0}, server2, tree2, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Depth 4 - Exact Zero boundaries", {0.0, 0.0}, server2, tree2, context, public_key, secret_key, classes_num)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}

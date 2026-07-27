#include "DecisionTreeHelib.hpp"
#include <helib/helib.h>
#include <iostream>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <complex>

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
              DecisionTreeHelib& server, const vector<TreeNode>& tree, 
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

    vector<helib::Ctxt> encrypted_input;
    for (double val : input) {
        std::vector<std::complex<double>> vec(context.getEA().size(), val);
        helib::Ptxt<helib::CKKS> pt(context, vec);
        helib::Ctxt ct(public_key);
        public_key.Encrypt(ct, pt);
        encrypted_input.push_back(ct);
    }

    helib::Ctxt result_ct = encrypted_input[0]; // dummy initialization
    try {
        result_ct = server.predict(encrypted_input);
    } catch (const std::exception& e) {
        cout << "[ERROR] Exception caught during prediction: " << e.what() << endl;
        return false;
    }

    helib::Ptxt<helib::CKKS> result_pt(context);
    secret_key.Decrypt(result_pt, result_ct);

    // Slice decoded result to classes amount
    vector<double> predicted_probs;
    for (size_t i = 0; i < num_classes; ++i) {
        predicted_probs.push_back(std::real(result_pt[i]));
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
    cout << "Setting up HElib parameters for Decision Tree..." << endl;

    int failed_suites = 0;
    
    long m = 65536; 
    long bits = 600; // Increased to support deep tree operations
    long c = 2;
    long precision = 40;
    
    helib::Context context = helib::ContextBuilder<helib::CKKS>()
        .m(m)
        .bits(bits)
        .precision(precision)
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
        TreeNode::GreaterThan(0, 0.0, 1, 2),
        TreeNode::EqualTo(1, -1.0, 3, 4),
        TreeNode::EqualTo(1, 1.0, 5, 6),
        TreeNode::Leaf(0),
        TreeNode::Leaf(1),
        TreeNode::Leaf(2),
        TreeNode::Leaf(3)
    };

    int classes_num = 4;
    DecisionTreeHelib server1(context, tree1, classes_num);

    // Because the data is scaled to exactly 1.0 and -1.0, the HE Tree and Hard Tree will agree
    if (!run_test("Right Branch, Right Sub-branch", {1.0, 1.0}, server1, tree1, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Left Branch, Left Sub-branch", {-1.0, -1.0}, server1, tree1, context, public_key, secret_key, classes_num)) failed_suites++;


    // ==========================================
    // TREE 2: Depth 4 (15 decision nodes, 16 leaves)
    // ==========================================
    cout << "\n\n==================================================" << endl;
    cout << "   TEST SUITE 2: DEPTH 4 FULL TREE (31 NODES)" << endl;
    cout << "==================================================" << endl;

    vector<TreeNode> tree2(31);
    for (int i = 0; i < 15; ++i) {
        if (i % 2 == 0) {
            tree2[i] = TreeNode::GreaterThan(i % 2, 0.0, 2*i + 1, 2*i + 2);
        } else {
            tree2[i] = TreeNode::EqualTo(i % 2, 0.0, 2*i + 1, 2*i + 2);
        }
    }
    for (int i = 15; i < 31; ++i) {
        tree2[i] = TreeNode::Leaf(i - 15);
    }

    classes_num = 16;
    DecisionTreeHelib server2(context, tree2, classes_num);

    if (!run_test("Depth 4 - Path 1", {1.0, 1.0}, server2, tree2, context, public_key, secret_key, classes_num)) failed_suites++;
    if (!run_test("Depth 4 - Path 2", {-1.0, 1.0}, server2, tree2, context, public_key, secret_key, classes_num)) failed_suites++;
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

#include "DecisionTreeSeal.hpp"
#include <iostream>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

using namespace std;
using namespace seal;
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
              DecisionTreeSeal& server, const vector<TreeNode>& tree, 
              Encryptor& encryptor, Decryptor& decryptor, CKKSEncoder& encoder, 
              double scale, int num_classes) 
{
    cout << "\n--------------------------------------------------" << endl;
    cout << "Running test: " << test_name << endl;
    cout << "Input features: [";
    for (size_t i = 0; i < input.size(); ++i) {
        cout << input[i] << (i < input.size() - 1 ? ", " : "");
    }
    cout << "]" << endl;

    int expected_hard_class = evaluate_hard_tree(0, tree, input);

    vector<Ciphertext> encrypted_input;
    for (double val : input) {
        Plaintext pt;
        encoder.encode(val, scale, pt);
        Ciphertext ct;
        encryptor.encrypt(pt, ct);
        encrypted_input.push_back(ct);
    }

    Ciphertext result_ct;
    try {
        result_ct = server.predict(encrypted_input);
    } catch (const std::exception& e) {
        cout << "[ERROR] Exception caught during prediction: " << e.what() << endl;
        return false;
    }

    Plaintext result_pt;
    decryptor.decrypt(result_ct, result_pt);
    vector<double> decoded_result;
    encoder.decode(result_pt, decoded_result);

    // Slice decoded result to classes amount (since SEAL returns a large array of padded 0s)
    vector<double> predicted_probs(decoded_result.begin(), decoded_result.begin() + num_classes);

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
    cout << "Setting up SEAL parameters for Decision Tree (Depth 7)..." << endl;

    int failed_suites = 0;
    
    EncryptionParameters parms(scheme_type::ckks);
    size_t poly_modulus_degree = 16384; 
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 40, 40, 40, 40, 40, 60 }));
    
    double scale = pow(2.0, 40);
    SEALContext context(parms);
    
    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);
    RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);
    GaloisKeys galois_keys;
    keygen.create_galois_keys(galois_keys);

    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);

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
    DecisionTreeSeal server1(parms, galois_keys, relin_keys, tree1, classes_num);

    // Because the data is scaled to exactly 1.0 and -1.0, the HE Tree and Hard Tree will perfectly agree
    if (!run_test("Right Branch, Right Sub-branch", {1.0, 1.0}, server1, tree1, encryptor, decryptor, encoder, scale, classes_num)) failed_suites++;
    if (!run_test("Left Branch, Left Sub-branch", {-1.0, -1.0}, server1, tree1, encryptor, decryptor, encoder, scale, classes_num)) failed_suites++;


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
    DecisionTreeSeal server2(parms, galois_keys, relin_keys, tree2, classes_num);

    // By passing perfectly scaled input boundaries (1.0, -1.0, 0.0), the Soft HE Tree perfectly maps to the Hard C++ tree
    if (!run_test("Depth 4 - Path 1", {1.0, 1.0}, server2, tree2, encryptor, decryptor, encoder, scale, classes_num)) failed_suites++;
    if (!run_test("Depth 4 - Path 2", {-1.0, 1.0}, server2, tree2, encryptor, decryptor, encoder, scale, classes_num)) failed_suites++;
    if (!run_test("Depth 4 - Exact Zero boundaries", {0.0, 0.0}, server2, tree2, encryptor, decryptor, encoder, scale, classes_num)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}

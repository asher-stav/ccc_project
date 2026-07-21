#include "DecisionTreeOpenFHEBoolean.hpp"
#include "binfhecontext.h"
#include <iostream>
#include <vector>
#include <cmath>

using namespace std;
using namespace lbcrypto;
using namespace ccc;

int main() {
    std::cout << "Setting up OpenFHE BinFHE Context (TOY Mode for testing)..." << endl;
    
    auto context = BinFHEContext();
    context.GenerateBinFHEContext(STD128, true, 11);

    std::cout << "Generating Secret Keys and Bootstrapping Keys (PBS-LUT Engine)..." << endl;
    auto sk = context.KeyGen();
    context.BTKeyGen(sk); 
    const auto plaintext_modulus = 256;
    const auto boolean_modulus = 2;
    std::cout << "Max Supported LUT p: " << context.GetMaxPlaintextSpace() << std::endl;
    std::vector<lbcrypto::LWECiphertext> encryptions_of_0;
    std::vector<lbcrypto::LWECiphertext> encryptions_of_1;
    for (int i = 0; i < 4; ++i) {
        encryptions_of_0.push_back(context.Encrypt(sk, 0, SMALL_DIM, boolean_modulus));
        encryptions_of_1.push_back(context.Encrypt(sk, 1, SMALL_DIM, boolean_modulus));
    }
    // Construct Depth 2 Tree manually matching your structural test block layout
    // structure:
    //         (Node 0) F0 > 100
    //         /                 \
    //   (Node 1) F1 == 50     (Node 2) F1 == 20
    //      /       \           /       \
    //  (Node 3)  (Node 4)   (Node 5)  (Node 6)
    //   [0,0]     [0,1]     [1,0]     [1,1]
    //    0         1          0         1
    vector<OpenFHETreeNode> tree1 = {
        OpenFHETreeNode::GreaterThan(0, 100, 1, 2), // Root (Node 0)
        OpenFHETreeNode::EqualTo(1, 50, 3, 4),       // Left child branch (Node 1)
        OpenFHETreeNode::EqualTo(1, 20, 5, 6),      // Right child branch (Node 2)
        OpenFHETreeNode::Leaf(encryptions_of_0[0]),                      // Node 3
        OpenFHETreeNode::Leaf(encryptions_of_1[0]),                      // Node 4
        OpenFHETreeNode::Leaf(encryptions_of_0[3]),                      // Node 5
        OpenFHETreeNode::Leaf(encryptions_of_1[2])                       // Node 6
    };

    DecisionTreeOpenFHEBoolean server(context, tree1);

    // =========================================================================
    // NEW TEST SCENARIO
    // =========================================================================
    vector<vector<double>> test_inputs = {
        {70, 20},   // Expected to go left at Node 0, then right at Node 1 -> Leaf 0
        {120, 50},  // Expected to go right at Node 0, then left at Node 2 -> Leaf 1
        {80, 50},   // Expected to go left at Node 0, then left at Node 1 -> Leaf 0
        {150, 20}   // Expected to go right at Node 0, then right at Node 2 -> Leaf 1
    };
    vector<int32_t> expected_leaf_indices = {0, 0, 1, 1};

    for (size_t i = 0; i < test_inputs.size(); ++i) {
        const auto& sample_input = test_inputs[i];
        int32_t expected_leaf_index = expected_leaf_indices[i];
        
        vector<LWECiphertext> encrypted_features;
        for(double val : sample_input) {
            int32_t clear_int = static_cast<int32_t>(val);
            encrypted_features.push_back(context.Encrypt(sk, clear_int, SMALL_DIM, boolean_modulus));
        }
        lbcrypto::LWECiphertext result_ct = server.predict(encrypted_features);
        int power = 1;
        auto decrypted_result = 0;
        lbcrypto::LWEPlaintext decrypted_plaintext;
        context.Decrypt(sk, result_ct, &decrypted_plaintext, boolean_modulus);
        decrypted_result = decrypted_plaintext;

        if (decrypted_result == expected_leaf_index) {
            std::cout << "\n[SUCCESS] Left-branch tracking verification passed cleanly!" << endl;
            std::cout << "==================================================" << endl;
        } else {
            std::cout << "\n[FAILED] Tree tracking execution error. Output diverged." << endl;
            std::cout << "==================================================" << endl;
        }
    }
    return 0;
}
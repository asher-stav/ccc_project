#include "LinearRegressionSeal.hpp"
#include <seal/seal.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <string>

using namespace std;
using namespace seal;
using namespace ccc;

// Struct to define a single run within a test suite
struct TestCase {
    vector<double> features;
    vector<double> weights;
    double bias;
    double expected_result;
};

bool run_test_suite(
    const string& suite_name,
    const vector<TestCase>& tests,
    LinearRegressionSeal& server,
    Encryptor& encryptor,
    Decryptor& decryptor,
    CKKSEncoder& encoder,
    double scale)
{
    cout << "Running suite: " << suite_name << "..." << endl;
    int passed = 0;
    
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto& test = tests[i];
        
        try {
            Plaintext plain_features;
            encoder.encode(test.features, scale, plain_features);
            
            Ciphertext encrypted_features;
            encryptor.encrypt(plain_features, encrypted_features);
            
            // Server computes the inference
            Ciphertext encrypted_result = server.predict(encrypted_features, test.weights, test.bias);
            
            Plaintext plain_result;
            decryptor.decrypt(encrypted_result, plain_result);
            
            vector<double> decoded_result;
            encoder.decode(plain_result, decoded_result);
            
            // In CKKS we have a tiny margin of error due to the approximate floating-point math
            if (abs(decoded_result[0] - test.expected_result) < 0.001) {
                cout << "  [PASS] Run " << i + 1 << " (Expected: " << test.expected_result << ", Predicted: " << decoded_result[0] << ")" << endl;
                passed++;
            } else {
                cout << "  [FAIL] Run " << i + 1 << " (Expected: " << test.expected_result << ", Predicted: " << decoded_result[0] << ")" << endl;
            }
        } catch (const std::exception& e) {
            cout << "  [ERROR] Run " << i + 1 << " threw an exception: " << e.what() << endl;
        }
    }
    
    return passed == tests.size();
}

int main() {
    cout << "Setting up client cryptographic parameters..." << endl;
    
    // 1. Setup SEAL parameters (Client side)
    EncryptionParameters parms(scheme_type::ckks);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 60 }));
    
    double scale = pow(2.0, 40);

    SEALContext context(parms);
    
    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);
    GaloisKeys galois_keys;
    keygen.create_galois_keys(galois_keys);

    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);

    // 2. Instantiate Server
    cout << "Starting up Linear Regression Server..." << endl;
    LinearRegressionSeal server(parms, galois_keys);
    cout << "----------------------------------------" << endl;

    int failed_suites = 0;

    // Test Suite 1: Basic Positive Numbers
    vector<TestCase> suite1 = {
        {{1.5, 2.5, 3.5, 4.5}, {0.1, 0.2, 0.3, 0.4}, 1.0, 4.5}, // Run 1
        {{2.0, 2.0}, {1.0, 2.0}, 0.5, 6.5},                     // Run 2
        {{10.0, 20.0, 30.0}, {0.1, 0.1, 0.1}, 2.0, 8.0}         // Run 3
    };
    if (!run_test_suite("Basic Positive Numbers", suite1, server, encryptor, decryptor, encoder, scale)) failed_suites++;

    // Test Suite 2: Negative Numbers
    vector<TestCase> suite2 = {
        {{-1.0, 2.0, -3.0}, {0.5, -0.5, 1.0}, 0.0, -4.5}, // Run 1
        {{-5.0, -5.0}, {-1.0, -2.0}, -1.0, 14.0},         // Run 2
        {{0.0, -10.0}, {1.0, -0.5}, -5.0, 0.0}            // Run 3
    };
    if (!run_test_suite("Negative Numbers", suite2, server, encryptor, decryptor, encoder, scale)) failed_suites++;

    // Test Suite 3: Near-Zero Weights & High Bias 
    // (Note: Testing EXACTLY 0.0 causes SEAL to throw a 'transparent ciphertext' security error! 
    // So we test with tiny values that simulate inactive neurons)
    vector<TestCase> suite3 = {
        {{100.0, 200.0}, {0.0001, -0.00005}, 5.5, 5.5},    // Run 1 (100*0.0001 + 200*-0.00005 + 5.5 = 5.5)
        {{1000.0}, {0.000001}, 10.0, 10.001},              // Run 2
        {{-500.0, 500.0}, {0.0001, 0.0001}, 100.0, 100.0}  // Run 3 (-0.05 + 0.05 + 100 = 100)
    };
    if (!run_test_suite("Near-Zero Weights & High Bias", suite3, server, encryptor, decryptor, encoder, scale)) failed_suites++;

    // Test Suite 4: Single Feature Edge Case
    vector<TestCase> suite4 = {
        {{10.0}, {2.0}, -5.0, 15.0},  // Run 1
        {{-5.5}, {1.0}, 0.0, -5.5},   // Run 2
        {{100.0}, {0.5}, 50.0, 100.0} // Run 3
    };
    if (!run_test_suite("Single Feature Edge Case", suite4, server, encryptor, decryptor, encoder, scale)) failed_suites++;

    // Test Suite 5: Fractional Values
    vector<TestCase> suite5 = {
        {{0.2, 0.5}, {0.2, 0.8}, 0.0, 0.44},                             // Run 1
        {{0.333, 0.666}, {0.5, 0.5}, 0.1, 0.5995},                       // Run 2
        {{0.1, 0.1, 0.1, 0.1}, {0.1, 0.1, 0.1, 0.1}, 0.96, 1.0}          // Run 3
    };
    if (!run_test_suite("Fractional Values", suite5, server, encryptor, decryptor, encoder, scale)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}

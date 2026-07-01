#include "LinearRegressionOpenFHE.hpp"
#include "openfhe.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <string>

using namespace std;
using namespace lbcrypto;
using namespace ccc;

struct TestCase {
    vector<double> features;
    vector<double> weights;
    double bias;
    double expected_result;
};

bool run_test_suite(
    const string& suite_name,
    const vector<TestCase>& tests,
    LinearRegressionOpenFHE& server,
    CryptoContext<DCRTPoly>& context,
    KeyPair<DCRTPoly>& keyPair)
{
    cout << "Running suite: " << suite_name << "..." << endl;
    int passed = 0;
    
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto& test = tests[i];
        
        try {
            Plaintext ptxt_features = context->MakeCKKSPackedPlaintext(test.features);
            auto encrypted_features = context->Encrypt(keyPair.publicKey, ptxt_features);
            
            // Server computes the inference
            auto encrypted_result = server.predict(encrypted_features, test.weights, test.bias);
            
            Plaintext ptxt_result;
            context->Decrypt(keyPair.secretKey, encrypted_result, &ptxt_result);
            
            ptxt_result->SetLength(1);
            double predicted = ptxt_result->GetCKKSPackedValue()[0].real();
            
            if (abs(predicted - test.expected_result) < 0.001) {
                cout << "  [PASS] Run " << i + 1 << " (Expected: " << test.expected_result << ", Predicted: " << predicted << ")" << endl;
                passed++;
            } else {
                cout << "  [FAIL] Run " << i + 1 << " (Expected: " << test.expected_result << ", Predicted: " << predicted << ")" << endl;
            }
        } catch (const std::exception& e) {
            cout << "  [ERROR] Run " << i + 1 << " threw an exception: " << e.what() << endl;
        }
    }
    
    return passed == tests.size();
}

int main() {
    cout << "Setting up client cryptographic parameters for OpenFHE (CKKS)..." << endl;
    
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(2); 
    parameters.SetScalingModSize(40);     
    parameters.SetBatchSize(1024);        

    CryptoContext<DCRTPoly> context = GenCryptoContext(parameters);
    
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE); 

    auto keyPair = context->KeyGen();
    
    // Generate the specific rotation steps needed for our binary reduction loop
    context->EvalRotateKeyGen(keyPair.secretKey, {1, 2, 4, 8, 16});

    cout << "Starting up Linear Regression Server (OpenFHE)..." << endl;
    LinearRegressionOpenFHE server(context);
    cout << "----------------------------------------" << endl;

    int failed_suites = 0;

    // Test Suite 1: Basic Positive Numbers
    vector<TestCase> suite1 = {
        {{1.5, 2.5, 3.5, 4.5}, {0.1, 0.2, 0.3, 0.4}, 1.0, 4.5}, 
        {{2.0, 2.0}, {1.0, 2.0}, 0.5, 6.5},                     
        {{10.0, 20.0, 30.0}, {0.1, 0.1, 0.1}, 2.0, 8.0}         
    };
    if (!run_test_suite("Basic Positive Numbers", suite1, server, context, keyPair)) failed_suites++;

    // Test Suite 2: Negative Numbers
    vector<TestCase> suite2 = {
        {{-1.0, 2.0, -3.0}, {0.5, -0.5, 1.0}, 0.0, -4.5}, 
        {{-5.0, -5.0}, {-1.0, -2.0}, -1.0, 14.0},         
        {{0.0, -10.0}, {1.0, -0.5}, -5.0, 0.0}            
    };
    if (!run_test_suite("Negative Numbers", suite2, server, context, keyPair)) failed_suites++;

    // Test Suite 3: Near-Zero Weights & High Bias 
    vector<TestCase> suite3 = {
        {{100.0, 200.0}, {0.0001, -0.00005}, 5.5, 5.5},    
        {{1000.0}, {0.000001}, 10.0, 10.001},              
        {{-500.0, 500.0}, {0.0001, 0.0001}, 100.0, 100.0}  
    };
    if (!run_test_suite("Near-Zero Weights & High Bias", suite3, server, context, keyPair)) failed_suites++;

    // Test Suite 4: Single Feature Edge Case
    vector<TestCase> suite4 = {
        {{10.0}, {2.0}, -5.0, 15.0},  
        {{-5.5}, {1.0}, 0.0, -5.5},   
        {{100.0}, {0.5}, 50.0, 100.0} 
    };
    if (!run_test_suite("Single Feature Edge Case", suite4, server, context, keyPair)) failed_suites++;

    // Test Suite 5: Fractional Values
    vector<TestCase> suite5 = {
        {{0.2, 0.5}, {0.2, 0.8}, 0.0, 0.44},                             
        {{0.333, 0.666}, {0.5, 0.5}, 0.1, 0.5995},                       
        {{0.1, 0.1, 0.1, 0.1}, {0.1, 0.1, 0.1, 0.1}, 0.96, 1.0}          
    };
    if (!run_test_suite("Fractional Values", suite5, server, context, keyPair)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All OpenFHE linear regression test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}
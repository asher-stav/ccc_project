#include "LinearRegressionHelib.hpp"
#include <helib/helib.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <complex>

using namespace std;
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
    LinearRegressionHelib& server,
    const helib::Context& context,
    const helib::PubKey& public_key,
    const helib::SecKey& secret_key)
{
    cout << "Running suite: " << suite_name << "..." << endl;
    int passed = 0;
    
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto& test = tests[i];
        
        try {
            std::vector<std::complex<double>> vec(context.getEA().size(), 0.0);
            for (size_t j = 0; j < test.features.size(); ++j) {
                vec[j] = test.features[j];
            }
            helib::Ptxt<helib::CKKS> ptxt_features(context, vec);
            helib::Ctxt encrypted_features(public_key);
            public_key.Encrypt(encrypted_features, ptxt_features);
            
            // Server computes the inference
            helib::Ctxt encrypted_result = server.predict(encrypted_features, test.weights, test.bias);
            
            helib::Ptxt<helib::CKKS> ptxt_result(context);
            secret_key.Decrypt(ptxt_result, encrypted_result);
            
            double predicted = std::real(ptxt_result[0]);
            
            // In CKKS we have a tiny margin of error due to the approximate floating-point math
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
    cout << "Setting up client cryptographic parameters for HElib..." << endl;
    
    // 1. Setup HElib parameters
    long m = 16384; 
    long bits = 119;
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

    // 2. Instantiate Server
    cout << "Starting up Linear Regression Server (HElib)..." << endl;
    LinearRegressionHelib server(context);
    cout << "----------------------------------------" << endl;

    int failed_suites = 0;

    // Test Suite 1: Basic Positive Numbers
    vector<TestCase> suite1 = {
        {{1.5, 2.5, 3.5, 4.5}, {0.1, 0.2, 0.3, 0.4}, 1.0, 4.5}, // Run 1
        {{2.0, 2.0}, {1.0, 2.0}, 0.5, 6.5},                     // Run 2
        {{10.0, 20.0, 30.0}, {0.1, 0.1, 0.1}, 2.0, 8.0}         // Run 3
    };
    if (!run_test_suite("Basic Positive Numbers", suite1, server, context, public_key, secret_key)) failed_suites++;

    // Test Suite 2: Negative Numbers
    vector<TestCase> suite2 = {
        {{-1.0, 2.0, -3.0}, {0.5, -0.5, 1.0}, 0.0, -4.5}, // Run 1
        {{-5.0, -5.0}, {-1.0, -2.0}, -1.0, 14.0},         // Run 2
        {{0.0, -10.0}, {1.0, -0.5}, -5.0, 0.0}            // Run 3
    };
    if (!run_test_suite("Negative Numbers", suite2, server, context, public_key, secret_key)) failed_suites++;

    // Test Suite 3: Near-Zero Weights & High Bias 
    vector<TestCase> suite3 = {
        {{100.0, 200.0}, {0.0001, -0.00005}, 5.5, 5.5},    // Run 1 (100*0.0001 + 200*-0.00005 + 5.5 = 5.5)
        {{1000.0}, {0.000001}, 10.0, 10.001},              // Run 2
        {{-500.0, 500.0}, {0.0001, 0.0001}, 100.0, 100.0}  // Run 3 (-0.05 + 0.05 + 100 = 100)
    };
    if (!run_test_suite("Near-Zero Weights & High Bias", suite3, server, context, public_key, secret_key)) failed_suites++;

    // Test Suite 4: Single Feature Edge Case
    vector<TestCase> suite4 = {
        {{10.0}, {2.0}, -5.0, 15.0},  // Run 1
        {{-5.5}, {1.0}, 0.0, -5.5},   // Run 2
        {{100.0}, {0.5}, 50.0, 100.0} // Run 3
    };
    if (!run_test_suite("Single Feature Edge Case", suite4, server, context, public_key, secret_key)) failed_suites++;

    // Test Suite 5: Fractional Values
    vector<TestCase> suite5 = {
        {{0.2, 0.5}, {0.2, 0.8}, 0.0, 0.44},                             // Run 1
        {{0.333, 0.666}, {0.5, 0.5}, 0.1, 0.5995},                       // Run 2
        {{0.1, 0.1, 0.1, 0.1}, {0.1, 0.1, 0.1, 0.1}, 0.96, 1.0}          // Run 3
    };
    if (!run_test_suite("Fractional Values", suite5, server, context, public_key, secret_key)) failed_suites++;

    cout << "----------------------------------------" << endl;
    if (failed_suites == 0) {
        cout << "[SUCCESS] All test suites passed perfectly!" << endl;
        return 0;
    } else {
        cout << "[FAILED] " << failed_suites << " test suites failed!" << endl;
        return 1;
    }
}

#include "LinearRegressionServer.hpp"
#include <seal/seal.h>
#include <iostream>
#include <vector>
#include <cmath>

using namespace std;
using namespace seal;
using namespace ccc;

int main() {
    cout << "Setting up client parameters..." << endl;
    
    // 1. Setup SEAL parameters (Client side)
    EncryptionParameters parms(scheme_type::ckks);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    // We use a reasonably large prime set for CKKS to support multiplication and rescaling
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

    // 2. Client data
    vector<double> features = { 1.5, 2.5, 3.5, 4.5 };
    vector<double> weights  = { 0.1, 0.2, 0.3, 0.4 };
    double bias = 1.0;
    
    // Expected result: 1.5*0.1 + 2.5*0.2 + 3.5*0.3 + 4.5*0.4 + 1.0 
    // = 0.15 + 0.50 + 1.05 + 1.80 + 1.0 = 4.5
    
    Plaintext plain_features;
    encoder.encode(features, scale, plain_features);
    
    Ciphertext encrypted_features;
    encryptor.encrypt(plain_features, encrypted_features);
    
    cout << "Client generated keys and encrypted data." << endl;
    
    // 3. Server evaluation
    cout << "Server processing inference..." << endl;
    LinearRegressionSeal server(parms, galois_keys);
    
    Ciphertext encrypted_result = server.predict(encrypted_features, weights, bias);
    
    // 4. Client decryption
    cout << "Client decrypting result..." << endl;
    Plaintext plain_result;
    decryptor.decrypt(encrypted_result, plain_result);
    
    vector<double> decoded_result;
    encoder.decode(plain_result, decoded_result);
    
    cout << "----------------------------------------" << endl;
    cout << "Expected value : 4.5" << endl;
    cout << "Predicted value: " << decoded_result[0] << endl;
    cout << "----------------------------------------" << endl;
    
    // In CKKS we have a margin of error due to the approximate arithmetic
    if (abs(decoded_result[0] - 4.5) < 0.001) {
        cout << "[SUCCESS] Inference result is correct!" << endl;
        return 0;
    } else {
        cout << "[FAILED] Inference result is incorrect!" << endl;
        return 1;
    }
}

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "LinearRegressionSeal.hpp"
#include "LinearRegressionHelib.hpp"
#include "DecisionTreeSeal.hpp"
#include "DecisionTreeHelib.hpp"
#include "DecisionTreeHelibBoolean.hpp"
#include "DecisionTreeTFHE.hpp"
#include "TFHEBackend.hpp"
#include "TreeNode.hpp"

#include <seal/seal.h>
#include <helib/helib.h>

#include <vector>
#include <memory>
#include <cmath>
#include <complex>

namespace py = pybind11;

namespace ccc {

struct OpaqueCiphertextSeal { seal::Ciphertext ct; };
struct OpaqueCiphertextArraySeal { std::vector<seal::Ciphertext> cts; };

struct OpaqueCtxtHelib { helib::Ctxt ct; };
struct OpaqueCtxtArrayHelib { std::vector<helib::Ctxt> cts; };
struct OpaqueCtxt2DArrayHelib { std::vector<std::vector<helib::Ctxt>> cts; };

struct OpaqueEncBitsTFHE { tfhe::EncBitsPtr ct; };
struct OpaqueEncBitsArrayTFHE { std::vector<tfhe::EncBitsPtr> cts; };

class LRSealWrapper {
public:
    LRSealWrapper() {
        seal::EncryptionParameters parms(seal::scheme_type::ckks);
        size_t poly_modulus_degree = 8192;
        parms.set_poly_modulus_degree(poly_modulus_degree);
        parms.set_coeff_modulus(seal::CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 60 }));
        _scale = pow(2.0, 40);

        _context = std::make_shared<seal::SEALContext>(parms);
        seal::KeyGenerator keygen(*_context);
        _secret_key = keygen.secret_key();
        keygen.create_public_key(_public_key);
        keygen.create_galois_keys(_galois_keys);

        _encryptor = std::make_unique<seal::Encryptor>(*_context, _public_key);
        _decryptor = std::make_unique<seal::Decryptor>(*_context, _secret_key);
        _encoder = std::make_unique<seal::CKKSEncoder>(*_context);
        _server = std::make_unique<LinearRegressionSeal>(parms, _galois_keys);
    }

    OpaqueCiphertextSeal encrypt(const std::vector<double>& features) {
        seal::Plaintext plain_features;
        _encoder->encode(features, _scale, plain_features);
        
        OpaqueCiphertextSeal encrypted_features;
        _encryptor->encrypt(plain_features, encrypted_features.ct);
        return encrypted_features;
    }

    OpaqueCiphertextSeal predict(const OpaqueCiphertextSeal& encrypted_features, const std::vector<double>& weights, double bias) {
        OpaqueCiphertextSeal encrypted_result;
        encrypted_result.ct = _server->predict(encrypted_features.ct, weights, bias);
        return encrypted_result;
    }
    
    std::vector<double> decrypt(const OpaqueCiphertextSeal& encrypted_result) {
        seal::Plaintext plain_result;
        _decryptor->decrypt(encrypted_result.ct, plain_result);
        
        std::vector<double> result;
        _encoder->decode(plain_result, result);
        return result;
    }
private:
    std::shared_ptr<seal::SEALContext> _context;
    seal::SecretKey _secret_key;
    seal::PublicKey _public_key;
    seal::GaloisKeys _galois_keys;
    std::unique_ptr<seal::Encryptor> _encryptor;
    std::unique_ptr<seal::Decryptor> _decryptor;
    std::unique_ptr<seal::CKKSEncoder> _encoder;
    std::unique_ptr<LinearRegressionSeal> _server;
    double _scale;
};

class LRHelibWrapper {
public:
    LRHelibWrapper() {
        long m = 16384; 
        long bits = 119;
        long c = 2;
        long precision = 40;
        
        _context.reset(
            helib::ContextBuilder<helib::CKKS>()
            .m(m)
            .bits(bits)
            .precision(precision)
            .c(c)
            .buildPtr()
        );
        
        _secret_key = std::make_unique<helib::SecKey>(*_context);
        _secret_key->GenSecKey();
        helib::addSome1DMatrices(*_secret_key);
        _public_key = std::make_unique<helib::PubKey>(*_secret_key);
        
        _server = std::make_unique<LinearRegressionHelib>(*_context);
    }

    OpaqueCtxtHelib encrypt(const std::vector<double>& features) {
        std::vector<std::complex<double>> vec(_context->getEA().size(), 0.0);
        for (size_t j = 0; j < features.size(); ++j) {
            vec[j] = features[j];
        }
        helib::Ptxt<helib::CKKS> ptxt_features(*_context, vec);
        helib::Ctxt ct(*_public_key);
        _public_key->Encrypt(ct, ptxt_features);
        return OpaqueCtxtHelib{ct};
    }

    OpaqueCtxtHelib predict(const OpaqueCtxtHelib& encrypted_features, const std::vector<double>& weights, double bias) {
        helib::Ctxt res = _server->predict(encrypted_features.ct, weights, bias);
        return OpaqueCtxtHelib{res};
    }
    
    std::vector<double> decrypt(const OpaqueCtxtHelib& encrypted_result) {
        helib::Ptxt<helib::CKKS> ptxt_result(*_context);
        _secret_key->Decrypt(ptxt_result, encrypted_result.ct);
        
        std::vector<double> result;
        result.push_back(std::real(ptxt_result[0]));
        return result;
    }
private:
    std::unique_ptr<helib::Context> _context;
    std::unique_ptr<helib::SecKey> _secret_key;
    std::unique_ptr<helib::PubKey> _public_key;
    std::unique_ptr<LinearRegressionHelib> _server;
};

class DTSealWrapper {
public:
    DTSealWrapper(const std::vector<TreeNode>& tree_nodes) {
        seal::EncryptionParameters parms(seal::scheme_type::ckks);
        size_t poly_modulus_degree = 16384;
        parms.set_poly_modulus_degree(poly_modulus_degree);
        parms.set_coeff_modulus(seal::CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 40, 40, 40, 40, 40, 60 }));
        _scale = pow(2.0, 40);

        _context = std::make_shared<seal::SEALContext>(parms);
        seal::KeyGenerator keygen(*_context);
        _secret_key = keygen.secret_key();
        keygen.create_public_key(_public_key);
        keygen.create_galois_keys(_galois_keys);
        keygen.create_relin_keys(_relin_keys);

        _encryptor = std::make_unique<seal::Encryptor>(*_context, _public_key);
        _decryptor = std::make_unique<seal::Decryptor>(*_context, _secret_key);
        _encoder = std::make_unique<seal::CKKSEncoder>(*_context);
        _server = std::make_unique<DecisionTreeSeal>(parms, _galois_keys, _relin_keys, tree_nodes);
    }

    OpaqueCiphertextArraySeal encrypt(const std::vector<double>& features) {
        OpaqueCiphertextArraySeal encrypted_features;
        for (double val : features) {
            seal::Plaintext plain_feature;
            _encoder->encode(val, _scale, plain_feature);
            seal::Ciphertext encrypted_feature;
            _encryptor->encrypt(plain_feature, encrypted_feature);
            encrypted_features.cts.push_back(encrypted_feature);
        }
        return encrypted_features;
    }

    OpaqueCiphertextSeal predict(const OpaqueCiphertextArraySeal& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        OpaqueCiphertextSeal encrypted_result;
        encrypted_result.ct = _server->predict(encrypted_features.cts, leaf_classes);
        return encrypted_result;
    }
    
    std::vector<double> decrypt(const OpaqueCiphertextSeal& encrypted_result, size_t num_classes) {
        seal::Plaintext plain_result;
        _decryptor->decrypt(encrypted_result.ct, plain_result);
        
        std::vector<double> decoded_result;
        _encoder->decode(plain_result, decoded_result);

        std::vector<double> predicted_probs(decoded_result.begin(), decoded_result.begin() + num_classes);
        return predicted_probs;
    }
private:
    std::shared_ptr<seal::SEALContext> _context;
    seal::SecretKey _secret_key;
    seal::PublicKey _public_key;
    seal::GaloisKeys _galois_keys;
    seal::RelinKeys _relin_keys;
    std::unique_ptr<seal::Encryptor> _encryptor;
    std::unique_ptr<seal::Decryptor> _decryptor;
    std::unique_ptr<seal::CKKSEncoder> _encoder;
    std::unique_ptr<DecisionTreeSeal> _server;
    double _scale;
};

class DTHelibWrapper {
public:
    DTHelibWrapper(const std::vector<TreeNode>& tree_nodes) {
        long m = 65536; 
        long bits = 600;
        long c = 2;
        long precision = 40;
        
        _context.reset(
            helib::ContextBuilder<helib::CKKS>()
            .m(m)
            .bits(bits)
            .precision(precision)
            .c(c)
            .buildPtr()
        );
        
        _secret_key = std::make_unique<helib::SecKey>(*_context);
        _secret_key->GenSecKey();
        helib::addSome1DMatrices(*_secret_key);
        _public_key = std::make_unique<helib::PubKey>(*_secret_key);
        
        _server = std::make_unique<DecisionTreeHelib>(*_context, tree_nodes);
    }

    OpaqueCtxtArrayHelib encrypt(const std::vector<double>& features) {
        OpaqueCtxtArrayHelib encrypted_features;
        for (double val : features) {
            std::vector<std::complex<double>> vec(_context->getEA().size(), val);
            helib::Ptxt<helib::CKKS> pt(*_context, vec);
            helib::Ctxt ct(*_public_key);
            _public_key->Encrypt(ct, pt);
            encrypted_features.cts.push_back(ct);
        }
        return encrypted_features;
    }

    OpaqueCtxtHelib predict(const OpaqueCtxtArrayHelib& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        helib::Ctxt res = _server->predict(encrypted_features.cts, leaf_classes);
        return OpaqueCtxtHelib{res};
    }
    
    std::vector<double> decrypt(const OpaqueCtxtHelib& encrypted_result, size_t num_classes) {
        helib::Ptxt<helib::CKKS> ptxt_result(*_context);
        _secret_key->Decrypt(ptxt_result, encrypted_result.ct);
        
        std::vector<double> result;
        for (size_t i = 0; i < num_classes; ++i) {
            result.push_back(std::real(ptxt_result[i]));
        }
        return result;
    }
private:
    std::unique_ptr<helib::Context> _context;
    std::unique_ptr<helib::SecKey> _secret_key;
    std::unique_ptr<helib::PubKey> _public_key;
    std::unique_ptr<DecisionTreeHelib> _server;
};

class DTHelibBooleanWrapper {
public:
    DTHelibBooleanWrapper(const std::vector<TreeNode>& tree_nodes, long num_bits = 20) {
        _num_bits = num_bits;
        long k = 128;
        long tree_depth = log2(tree_nodes.size()); // Rough estimate based on number of nodes
        long p = 2;
        long r = 1;
        long c = 2;

        long d_total = std::ceil(std::log2(_num_bits)) + 1 + tree_depth; 
        long bits = 100 + d_total * 40; // noise handler - 40 bits per each multiplication, and 100 more to be safe
        long m = helib::FindM(k, bits, c, p, 1, 0, 0, true);

        _context.reset(
            helib::ContextBuilder<helib::BGV>()
            .m(m)
            .p(p)
            .r(r)
            .bits(bits)
            .c(c)
            .buildPtr()
        );
        
        _secret_key = std::make_unique<helib::SecKey>(*_context);
        _secret_key->GenSecKey();
        helib::addSome1DMatrices(*_secret_key);
        _public_key = std::make_unique<helib::PubKey>(*_secret_key);
        
        _server = std::make_unique<DecisionTreeHelibBoolean>(*_context, tree_nodes, _num_bits);
    }

    OpaqueCtxt2DArrayHelib encrypt(const std::vector<double>& features) {
        OpaqueCtxt2DArrayHelib encrypted_features_bits;
        
        for (double val : features) {
            long int_val = static_cast<long>(val);
            std::vector<helib::Ctxt> feature_bits;
            for (int i = 0; i < _num_bits; ++i) {
                long bit_val = (int_val >> i) & 1;
                std::vector<long> vec(_context->getEA().size(), bit_val);
                helib::Ptxt<helib::BGV> pt(*_context, vec);
                helib::Ctxt ct(*_public_key);
                _public_key->Encrypt(ct, pt);
                feature_bits.push_back(ct);
            }
            encrypted_features_bits.cts.push_back(feature_bits);
        }
        return encrypted_features_bits;
    }

    OpaqueCtxtHelib predict(const OpaqueCtxt2DArrayHelib& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        helib::Ctxt res = _server->predict(encrypted_features.cts, leaf_classes);
        return OpaqueCtxtHelib{res};
    }
    
    std::vector<double> decrypt(const OpaqueCtxtHelib& encrypted_result, size_t num_classes) {
        helib::Ptxt<helib::BGV> ptxt_result(*_context);
        _secret_key->Decrypt(ptxt_result, encrypted_result.ct);
        
        std::vector<double> result;
        for (size_t i = 0; i < num_classes; ++i) {
            long val = static_cast<long>(ptxt_result[i]);
            result.push_back(static_cast<double>(val));
        }
        return result;
    }
private:
    std::unique_ptr<helib::Context> _context;
    std::unique_ptr<helib::SecKey> _secret_key;
    std::unique_ptr<helib::PubKey> _public_key;
    std::unique_ptr<DecisionTreeHelibBoolean> _server;
    long _num_bits;
};

class DTTFHEWrapper {
public:
    DTTFHEWrapper(const std::vector<TreeNode>& tree_nodes, int bit_size = 20) {
        int min_lambda = 128;
        _params = new_default_gate_bootstrapping_parameters(min_lambda);
        _secret_key = new_random_gate_bootstrapping_secret_keyset(_params);
        const TFheGateBootstrappingCloudKeySet* cloud_key = &_secret_key->cloud;

        _server = std::make_unique<DecisionTreeTFHE>(cloud_key, tree_nodes, bit_size);
        _bit_size = bit_size;
    }

    ~DTTFHEWrapper() {
        delete_gate_bootstrapping_secret_keyset(_secret_key);
        delete_gate_bootstrapping_parameters(_params);
    }

    OpaqueEncBitsArrayTFHE encrypt(const std::vector<double>& features) {
        OpaqueEncBitsArrayTFHE encrypted_features;
        
        for (double val : features) {
            long int_val = static_cast<long>(val);

            auto result = std::make_shared<tfhe::TFHEEncryptedBits>(_bit_size);
            result->ciphertexts = new_gate_bootstrapping_ciphertext_array(_bit_size, _params);
    
            for (int i = 0; i < _bit_size; i++) {
                int bit = (int_val >> i) & 1;
                bootsSymEncrypt(&result->ciphertexts[i], bit, _secret_key);
            }
            encrypted_features.cts.push_back(result);
        }

        return encrypted_features;
    }

    OpaqueEncBitsTFHE predict(const OpaqueEncBitsArrayTFHE& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        tfhe::EncBitsPtr res = _server->predict(encrypted_features.cts, leaf_classes);
        return OpaqueEncBitsTFHE{res};
    }
    
    std::vector<double> decrypt(const OpaqueEncBitsTFHE& encrypted_result, size_t num_classes) {
        int32_t class_id = 0;
        for (int i = 0; i < encrypted_result.ct->num_bits; i++) {
            int bit = bootsSymDecrypt(&encrypted_result.ct->ciphertexts[i], _secret_key);
            class_id |= (bit << i);
        }
        
        std::vector<double> result(num_classes, 0.0);
        if (class_id >= 0 && class_id < static_cast<int>(num_classes)) {
            result[class_id] = 1.0;
        }
        return result;
    }

private:
    TFheGateBootstrappingParameterSet* _params;
    TFheGateBootstrappingSecretKeySet* _secret_key;
    std::unique_ptr<DecisionTreeTFHE> _server;
    int _bit_size;
};

} // namespace ccc


PYBIND11_MODULE(_cpp_real, m) {
    py::enum_<ccc::NodeType>(m, "NodeType")
        .value("LEAF", ccc::NodeType::LEAF)
        .value("GREATER_THAN", ccc::NodeType::GREATER_THAN)
        .value("EQUAL_TO", ccc::NodeType::EQUAL_TO)
        .export_values();

    py::class_<ccc::TreeNode>(m, "TreeNode")
        .def(py::init<>())
        .def_readwrite("type", &ccc::TreeNode::type)
        .def_readwrite("feature_index", &ccc::TreeNode::feature_index)
        .def_readwrite("threshold_or_target", &ccc::TreeNode::threshold_or_target)
        .def_readwrite("leaf_class", &ccc::TreeNode::leaf_class)
        .def_readwrite("left_child", &ccc::TreeNode::left_child)
        .def_readwrite("right_child", &ccc::TreeNode::right_child)
        .def_static("Leaf", &ccc::TreeNode::Leaf)
        .def_static("GreaterThan", &ccc::TreeNode::GreaterThan)
        .def_static("EqualTo", &ccc::TreeNode::EqualTo);
        
    // Opaque wrappers
    py::class_<ccc::OpaqueCiphertextSeal>(m, "OpaqueCiphertextSeal").def(py::init<>());
    py::class_<ccc::OpaqueCiphertextArraySeal>(m, "OpaqueCiphertextArraySeal").def(py::init<>());
    
    py::class_<ccc::OpaqueCtxtHelib>(m, "OpaqueCtxtHelib");
    py::class_<ccc::OpaqueCtxtArrayHelib>(m, "OpaqueCtxtArrayHelib").def(py::init<>());
    py::class_<ccc::OpaqueCtxt2DArrayHelib>(m, "OpaqueCtxt2DArrayHelib").def(py::init<>());
    
    py::class_<ccc::OpaqueEncBitsTFHE>(m, "OpaqueEncBitsTFHE");
    py::class_<ccc::OpaqueEncBitsArrayTFHE>(m, "OpaqueEncBitsArrayTFHE").def(py::init<>());

    // Model Wrappers
    py::class_<ccc::LRSealWrapper>(m, "LRSealWrapper")
        .def(py::init<>())
        .def("encrypt", &ccc::LRSealWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::LRSealWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("weights"),
             py::arg("bias"))
        .def("decrypt", &ccc::LRSealWrapper::decrypt, py::arg("encrypted_result"));

    py::class_<ccc::LRHelibWrapper>(m, "LRHelibWrapper")
        .def(py::init<>())
        .def("encrypt", &ccc::LRHelibWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::LRHelibWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("weights"),
             py::arg("bias"))
        .def("decrypt", &ccc::LRHelibWrapper::decrypt, py::arg("encrypted_result"));

    py::class_<ccc::DTSealWrapper>(m, "DTSealWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&>(), py::arg("tree_nodes"))
        .def("encrypt", &ccc::DTSealWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::DTSealWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("leaf_classes"))
        .def("decrypt",
             &ccc::DTSealWrapper::decrypt,
             py::arg("encrypted_result"),
             py::arg("num_classes"));

    py::class_<ccc::DTHelibWrapper>(m, "DTHelibWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&>(), py::arg("tree_nodes"))
        .def("encrypt", &ccc::DTHelibWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::DTHelibWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("leaf_classes"))
        .def("decrypt",
             &ccc::DTHelibWrapper::decrypt,
             py::arg("encrypted_result"),
             py::arg("num_classes"));
        
    py::class_<ccc::DTHelibBooleanWrapper>(m, "DTHelibBooleanWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&, int>(), py::arg("tree_nodes"), py::arg("num_bits") = 20)
        .def("encrypt", &ccc::DTHelibBooleanWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::DTHelibBooleanWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("leaf_classes"))
        .def("decrypt",
             &ccc::DTHelibBooleanWrapper::decrypt,
             py::arg("encrypted_result"),
             py::arg("num_classes"));

    py::class_<ccc::DTTFHEWrapper>(m, "DTTFHEWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&, int>(), py::arg("tree_nodes"), py::arg("bit_size") = 20)
        .def("encrypt", &ccc::DTTFHEWrapper::encrypt, py::arg("features"))
        .def("predict",
             &ccc::DTTFHEWrapper::predict,
             py::arg("encrypted_features"),
             py::arg("leaf_classes"))
        .def("decrypt",
             &ccc::DTTFHEWrapper::decrypt,
             py::arg("encrypted_result"),
             py::arg("num_classes"));
}

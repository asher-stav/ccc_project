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
#include "DecisionTreeOpenFHEBoolean.hpp"

#include <seal/seal.h>
#include <helib/helib.h>
#include "binfhecontext.h"

#include <vector>
#include <memory>
#include <cmath>
#include <complex>

using namespace lbcrypto;
namespace py = pybind11;

namespace ccc {

struct OpaqueCiphertextSeal { seal::Ciphertext ct; };
struct OpaqueCiphertextArraySeal { std::vector<seal::Ciphertext> cts; };

struct OpaqueCtxtHelib { helib::Ctxt ct; };
struct OpaqueCtxtArrayHelib { std::vector<helib::Ctxt> cts; };
struct OpaqueCtxt2DArrayHelib { std::vector<std::vector<helib::Ctxt>> cts; };

struct OpaqueEncBitsTFHE { tfhe::EncBitsPtr ct; };
struct OpaqueEncBitsArrayTFHE { std::vector<tfhe::EncBitsPtr> cts; };

struct OpaqueCtxtOpenFHEBoolean { LWECiphertext ct; };
struct OpaqueCtxtArrayOpenFHEBoolean { std::vector<LWECiphertext> ct; };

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
        OpaqueCtxtHelib encrypted_features{*_public_key}; // wait, helib Ctxt requires public key to construct
        // better to use copy constructor or empty construct
        // Actually, Ctxt requires PubKey ref. So:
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
    DTHelibBooleanWrapper(const std::vector<TreeNode>& tree_nodes) {
        long m = 21845; // Must be coprime to p=2
        long p = 2;
        long r = 1;
        long bits = 300;
        long c = 2;
        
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
        
        _server = std::make_unique<DecisionTreeHelibBoolean>(*_context, tree_nodes);
    }

    OpaqueCtxt2DArrayHelib encrypt(const std::vector<double>& features) {
        OpaqueCtxt2DArrayHelib encrypted_features_bits;
        int num_bits = 8;
        
        for (double val : features) {
            long int_val = static_cast<long>(val);
            std::vector<helib::Ctxt> feature_bits;
            for (int i = 0; i < num_bits; ++i) {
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
};

class DTTFHEWrapper {
public:
    DTTFHEWrapper(const std::vector<TreeNode>& tree_nodes, int bit_size = 8) {
        _backend = std::make_shared<tfhe::TFHEBackend>(110);
        _server = std::make_unique<DecisionTreeTFHE>(_backend, tree_nodes, bit_size);
        _bit_size = bit_size;
    }

    OpaqueEncBitsArrayTFHE encrypt(const std::vector<double>& features) {
        OpaqueEncBitsArrayTFHE encrypted_features;
        
        for (double val : features) {
            long int_val = static_cast<long>(val);
            encrypted_features.cts.push_back(_backend->encrypt_integer(int_val, _bit_size));
        }
        return encrypted_features;
    }

    OpaqueEncBitsTFHE predict(const OpaqueEncBitsArrayTFHE& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        tfhe::EncBitsPtr res = _server->predict(encrypted_features.cts, leaf_classes);
        return OpaqueEncBitsTFHE{res};
    }
    
    std::vector<double> decrypt(const OpaqueEncBitsTFHE& encrypted_result, size_t num_classes) {
        int32_t class_id = _backend->decrypt_integer(encrypted_result.ct);
        
        std::vector<double> result(num_classes, 0.0);
        if (class_id >= 0 && class_id < static_cast<int>(num_classes)) {
            result[class_id] = 1.0;
        }
        return result;
    }
private:
    std::shared_ptr<tfhe::TFHEBackend> _backend;
    std::unique_ptr<DecisionTreeTFHE> _server;
    int _bit_size;
};

class DTOpenFHEBooleanWrapper {
public:
    DTOpenFHEBooleanWrapper(const std::vector<TreeNode>& tree_nodes, int bit_size = 4) 
        : _bit_size(bit_size), _plaintext_modulus(16), _boolean_modulus(2) 
    {
        _context = lbcrypto::BinFHEContext();
        _context.GenerateBinFHEContext(STD128, true, 11);

        _sk = _context.KeyGen();
        _context.BTKeyGen(_sk); 

        std::vector<OpenFHETreeNode> openfhe_tree_nodes;
        for (const auto& node : tree_nodes) {
            OpenFHETreeNode openfhe_node;
            openfhe_node.type = static_cast<OpenFHENodeType>(node.type);
            openfhe_node.feature_index = node.feature_index;
            openfhe_node.threshold_or_target = node.threshold_or_target;
            openfhe_node.leaf_index = encrypt_integer(node.leaf_index);
            openfhe_node.left_child = node.left_child;
            openfhe_node.right_child = node.right_child;
            openfhe_tree_nodes.push_back(openfhe_node);
        }
        _server = std::make_unique<DecisionTreeOpenFHEBoolean>(_context, openfhe_tree_nodes);
    }

    OpaqueCtxtArrayOpenFHEBoolean encrypt(const std::vector<double>& features) {
        OpaqueCtxtArrayOpenFHEBoolean encrypted_features;
        for (double val : features) {
            int32_t clear_int = static_cast<int32_t>(val);
            encrypted_features.ct.push_back(
                _context.Encrypt(_sk, clear_int, SMALL_DIM, _plaintext_modulus)
            );
        }
        return encrypted_features;
    }

    OpaqueCtxtOpenFHEBoolean predict(const OpaqueCtxtArrayOpenFHEBoolean& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
        OpaqueCtxtOpenFHEBoolean encrypted_result;
        encrypted_result.ct = _server->predict(encrypted_features.ct);
        return encrypted_result;
    }

    std::vector<double> decrypt(const OpaqueCtxtOpenFHEBoolean& encrypted_result, size_t num_classes) {
        int class_id = 0;

        lbcrypto::LWEPlaintext decrypted_bit;
        _context.Decrypt(_sk, encrypted_result.ct, &decrypted_bit, _boolean_modulus);
        class_id = decrypted_bit;

        std::vector<double> result(num_classes, 0.0);
        if (class_id >= 0 && class_id < static_cast<int>(num_classes)) {
            result[class_id] = 1.0;
        }
        return result;
    }

private:
    lbcrypto::BinFHEContext _context;
    lbcrypto::LWEPrivateKey _sk;
    std::unique_ptr<DecisionTreeOpenFHEBoolean> _server;
    int _bit_size;
    uint32_t _plaintext_modulus;
    uint32_t _boolean_modulus;

    lbcrypto::LWECiphertext encrypt_integer(int value) {
        lbcrypto::LWECiphertext output;
        output = _context.Encrypt(_sk, value, SMALL_DIM, _plaintext_modulus);
        return output;
    }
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
        .def_readwrite("leaf_index", &ccc::TreeNode::leaf_index)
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

    py::class_<ccc::OpaqueCtxtOpenFHEBoolean>(m, "OpaqueCtxtOpenFHEBoolean").def(py::init<>());
    py::class_<ccc::OpaqueEncBitOpenFHEBoolean>(m, "OpaqueEncBitOpenFHEBoolean").def(py::init<>());

    // Model Wrappers
    py::class_<ccc::LRSealWrapper>(m, "LRSealWrapper")
        .def(py::init<>())
        .def("encrypt", &ccc::LRSealWrapper::encrypt)
        .def("predict", &ccc::LRSealWrapper::predict)
        .def("decrypt", &ccc::LRSealWrapper::decrypt);

    py::class_<ccc::LRHelibWrapper>(m, "LRHelibWrapper")
        .def(py::init<>())
        .def("encrypt", &ccc::LRHelibWrapper::encrypt)
        .def("predict", &ccc::LRHelibWrapper::predict)
        .def("decrypt", &ccc::LRHelibWrapper::decrypt);

    py::class_<ccc::DTSealWrapper>(m, "DTSealWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&>())
        .def("encrypt", &ccc::DTSealWrapper::encrypt)
        .def("predict", &ccc::DTSealWrapper::predict)
        .def("decrypt", &ccc::DTSealWrapper::decrypt);

    py::class_<ccc::DTHelibWrapper>(m, "DTHelibWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&>())
        .def("encrypt", &ccc::DTHelibWrapper::encrypt)
        .def("predict", &ccc::DTHelibWrapper::predict)
        .def("decrypt", &ccc::DTHelibWrapper::decrypt);
        
    py::class_<ccc::DTHelibBooleanWrapper>(m, "DTHelibBooleanWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&>())
        .def("encrypt", &ccc::DTHelibBooleanWrapper::encrypt)
        .def("predict", &ccc::DTHelibBooleanWrapper::predict)
        .def("decrypt", &ccc::DTHelibBooleanWrapper::decrypt);

    py::class_<ccc::DTTFHEWrapper>(m, "DTTFHEWrapper")
        .def(py::init<const std::vector<ccc::TreeNode>&, int>(), py::arg("tree_nodes"), py::arg("bit_size") = 8)
        .def("encrypt", &ccc::DTTFHEWrapper::encrypt)
        .def("predict", &ccc::DTTFHEWrapper::predict)
        .def("decrypt", &ccc::DTTFHEWrapper::decrypt);

    py::class_<ccc::DTOpenFHEBooleanWrapper>(m, "DTOpenFHEBooleanWrapper")
        .def(py::init<const std::vector<ccc::OpenFHETreeNode>&>())
        .def("encrypt", &ccc::DTOpenFHEBooleanWrapper::encrypt)
        .def("predict", &ccc::DTOpenFHEBooleanWrapper::predict)
        .def("decrypt", &ccc::DTOpenFHEBooleanWrapper::decrypt);
}

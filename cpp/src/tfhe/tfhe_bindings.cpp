#include "tfhe/TFHEBackend.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nlohmann/json.hpp>

namespace py = pybind11;

namespace ccc::tfhe {

class PyTFHEBackend {
public:
    explicit PyTFHEBackend(int lambda = 110) 
        : backend_(std::make_shared<TFHEBackend>(lambda)) {}

    EncBitsPtr encrypt(int32_t value, int bit_size) {
        return backend_->encrypt_integer(value, bit_size);
    }

    int32_t decrypt(const EncBitsPtr& encrypted_bits) {
        return backend_->decrypt_integer(encrypted_bits);
    }

    EncBitsPtr mux(const EncBitsPtr& cond, const EncBitsPtr& t_val, const EncBitsPtr& f_val) {
        return backend_->homomorphic_mux(cond, t_val, f_val);
    }

    EncBitsPtr compare_gte(const EncBitsPtr& a, const EncBitsPtr& b) {
        return backend_->compare_greater_or_equal(a, b);
    }

    void load_tree(const std::string& json_tree) {
        backend_->load_tree(json_tree);
    }

    EncBitsPtr inference_tree(const std::vector<EncBitsPtr>& encrypted_features, int bit_size) {
        return backend_->inference_tree(encrypted_features, bit_size);
    }

private:
    std::shared_ptr<TFHEBackend> backend_;
};

// Keep the function INSIDE the namespace
void init_tfhe_bindings(py::module_& m) {
    py::class_<ccc::tfhe::TFHEEncryptedBits, std::shared_ptr<ccc::tfhe::TFHEEncryptedBits>>(m, "TFHEEncryptedBits");

    py::class_<ccc::tfhe::PyTFHEBackend>(m, "TFHEBackend")
        .def(py::init<int>(), py::arg("lambda") = 110)
        .def("encrypt", &ccc::tfhe::PyTFHEBackend::encrypt)
        .def("decrypt", &ccc::tfhe::PyTFHEBackend::decrypt)
        .def("mux", &ccc::tfhe::PyTFHEBackend::mux)
        .def("compare_gte", &ccc::tfhe::PyTFHEBackend::compare_gte)
        .def("load_tree", &ccc::tfhe::PyTFHEBackend::load_tree)
        .def("inference_tree", &ccc::tfhe::PyTFHEBackend::inference_tree);
}

} // namespace ccc::tfhe
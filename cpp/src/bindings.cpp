#include "he/HEApproxOps.hpp"
#include "he/SealBackend.hpp"
#include "he/HelibBackend.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono> // for benchmarking

namespace py = pybind11;

namespace ccc::he {

EncVectorPtr run_linear_regression(
    const std::shared_ptr<HelibBackend>& backend,
    HEApproxOps& approx,
    const EncVectorPtr& features,
    const std::vector<double>& weights,
    double bias);

class PyEncryptedVector {
public:
    explicit PyEncryptedVector(EncVectorPtr value) : value(std::move(value))
    {
        if (!this->value) {
            throw std::invalid_argument("encrypted vector cannot be null");
        }
    }

    EncVectorPtr value;
};

class PySealHE {
public:
    explicit PySealHE(const HEConfig& config = HEConfig{})
        : backend_(std::make_shared<SealBackend>(config)), approx_(backend_)
    {
    }

    PyEncryptedVector encrypt(const std::vector<double>& values)
    {
        return PyEncryptedVector(backend_->encrypt(values));
    }

    std::vector<double> decrypt(const PyEncryptedVector& value)
    {
        return backend_->decrypt(value.value);
    }

    PyEncryptedVector add(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->add(a.value, b.value));
    }

    PyEncryptedVector sub(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->sub(a.value, b.value));
    }

    PyEncryptedVector mul(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->mul(a.value, b.value));
    }

    PyEncryptedVector add_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->add_plain(a.value, plain));
    }

    PyEncryptedVector sub_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->sub_plain(a.value, plain));
    }

    PyEncryptedVector mul_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->mul_plain(a.value, plain));
    }

    PyEncryptedVector rotate(const PyEncryptedVector& a, int steps)
    {
        return PyEncryptedVector(backend_->rotate(a.value, steps));
    }

    PyEncryptedVector polynomial_eval(const PyEncryptedVector& x, const std::vector<double>& coeffs)
    {
        return PyEncryptedVector(approx_.polynomial_eval(x.value, coeffs));
    }

    PyEncryptedVector reciprocal(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.reciprocal(x.value));
    }

    PyEncryptedVector divide(const PyEncryptedVector& numerator, const PyEncryptedVector& denominator)
    {
        return PyEncryptedVector(approx_.divide(numerator.value, denominator.value));
    }

    PyEncryptedVector log(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.log(x.value));
    }

    PyEncryptedVector sigmoid(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.sigmoid(x.value));
    }

    PyEncryptedVector compare_greater(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(approx_.compare_greater(a.value, b.value));
    }

    PyEncryptedVector entropy(const std::vector<PyEncryptedVector>& probabilities)
    {
        std::vector<EncVectorPtr> values;
        values.reserve(probabilities.size());
        for (const auto& probability : probabilities) {
            values.push_back(probability.value);
        }
        return PyEncryptedVector(approx_.entropy(values));
    }

    PyEncryptedVector information_gain(
        const PyEncryptedVector& parent_entropy,
        const std::vector<PyEncryptedVector>& child_weights,
        const std::vector<PyEncryptedVector>& child_entropies)
    {
        std::vector<EncVectorPtr> weights;
        std::vector<EncVectorPtr> entropies;
        weights.reserve(child_weights.size());
        entropies.reserve(child_entropies.size());
        for (const auto& weight : child_weights) {
            weights.push_back(weight.value);
        }
        for (const auto& entropy : child_entropies) {
            entropies.push_back(entropy.value);
        }
        return PyEncryptedVector(approx_.information_gain(parent_entropy.value, weights, entropies));
    }

    PyEncryptedVector sum_slots(const PyEncryptedVector& x, std::size_t count)
    {
        return PyEncryptedVector(approx_.sum_slots(x.value, count));
    }

    std::size_t slot_count() const
    {
        return backend_->slot_count();
    }

private:
    std::shared_ptr<SealBackend> backend_;
    HEApproxOps approx_;
};

class PyHelibHE {
public:
    explicit PyHelibHE(const HEConfig& config = HEConfig{})
        : backend_(std::make_shared<HelibBackend>(config)), approx_(backend_)
    {
    }

    PyEncryptedVector encrypt(const std::vector<double>& values)
    {
        return PyEncryptedVector(backend_->encrypt(values));
    }

    std::vector<double> decrypt(const PyEncryptedVector& value)
    {
        return backend_->decrypt(value.value);
    }

    PyEncryptedVector add(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->add(a.value, b.value));
    }

    PyEncryptedVector sub(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->sub(a.value, b.value));
    }

    PyEncryptedVector mul(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(backend_->mul(a.value, b.value));
    }

    PyEncryptedVector add_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->add_plain(a.value, plain));
    }

    PyEncryptedVector sub_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->sub_plain(a.value, plain));
    }

    PyEncryptedVector mul_plain(const PyEncryptedVector& a, const std::vector<double>& plain)
    {
        return PyEncryptedVector(backend_->mul_plain(a.value, plain));
    }

    PyEncryptedVector rotate(const PyEncryptedVector& a, int steps)
    {
        return PyEncryptedVector(backend_->rotate(a.value, steps));
    }

    PyEncryptedVector polynomial_eval(const PyEncryptedVector& x, const std::vector<double>& coeffs)
    {
        return PyEncryptedVector(approx_.polynomial_eval(x.value, coeffs));
    }

    PyEncryptedVector reciprocal(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.reciprocal(x.value));
    }

    PyEncryptedVector divide(const PyEncryptedVector& numerator, const PyEncryptedVector& denominator)
    {
        return PyEncryptedVector(approx_.divide(numerator.value, denominator.value));
    }

    PyEncryptedVector log(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.log(x.value));
    }

    PyEncryptedVector sigmoid(const PyEncryptedVector& x)
    {
        return PyEncryptedVector(approx_.sigmoid(x.value));
    }

    PyEncryptedVector compare_greater(const PyEncryptedVector& a, const PyEncryptedVector& b)
    {
        return PyEncryptedVector(approx_.compare_greater(a.value, b.value));
    }

    PyEncryptedVector entropy(const std::vector<PyEncryptedVector>& probabilities)
    {
        std::vector<EncVectorPtr> values;
        values.reserve(probabilities.size());
        for (const auto& probability : probabilities) {
            values.push_back(probability.value);
        }
        return PyEncryptedVector(approx_.entropy(values));
    }

    PyEncryptedVector information_gain(
        const PyEncryptedVector& parent_entropy,
        const std::vector<PyEncryptedVector>& child_weights,
        const std::vector<PyEncryptedVector>& child_entropies)
    {
        std::vector<EncVectorPtr> weights;
        std::vector<EncVectorPtr> entropies;
        weights.reserve(child_weights.size());
        entropies.reserve(child_entropies.size());
        for (const auto& weight : child_weights) {
            weights.push_back(weight.value);
        }
        for (const auto& entropy : child_entropies) {
            entropies.push_back(entropy.value);
        }
        return PyEncryptedVector(approx_.information_gain(parent_entropy.value, weights, entropies));
    }

    PyEncryptedVector run_linear_regression(const PyEncryptedVector& encrypted_features, const std::vector<double>& weights, double bias) 
    {
        // 1. Pass the underlying C++ pointers to inference.cpp
        auto raw_result = ccc::he::run_linear_regression(
            backend_, 
            approx_, 
            encrypted_features.value, 
            weights, 
            bias
        );
        
        // 2. Wrap the resulting pointer back into the Python object
        return PyEncryptedVector(raw_result);
    }

    double benchmark_run_linear_regression(const PyEncryptedVector& encrypted_features, const std::vector<double>& weights, double bias, long iterations)
    {
        auto start_time = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; i++) {
            ccc::he::run_linear_regression(
                backend_, 
                approx_, 
                encrypted_features.value, 
                weights, 
                bias
            );
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
        double total_ms = static_cast<double>(total_time) / 1000.0;
        double average_ms = total_ms / static_cast<double>(iterations);
        return average_ms;
    }

    PyEncryptedVector sum_slots(const PyEncryptedVector& x, std::size_t count)
    {
        return PyEncryptedVector(approx_.sum_slots(x.value, count));
    }

    std::size_t slot_count() const
    {
        return backend_->slot_count();
    }

private:
    std::shared_ptr<HelibBackend> backend_;
    HEApproxOps approx_;
};

}  // namespace ccc::he

namespace ccc::tfhe {
    void init_tfhe_bindings(py::module_& m);
}

PYBIND11_MODULE(_ccc_he, m)
{
    m.doc() = "CCC Homomorphic Encryption C++ Backend";

    py::class_<ccc::he::HEConfig>(m, "HEConfig")
        .def(py::init<>())
        .def_readwrite("poly_modulus_degree", &ccc::he::HEConfig::poly_modulus_degree)
        .def_readwrite("scale_bits", &ccc::he::HEConfig::scale_bits)
        .def_readwrite("coeff_modulus_bits", &ccc::he::HEConfig::coeff_modulus_bits);

    py::class_<ccc::he::PyEncryptedVector>(m, "EncryptedVector")
        .def_property_readonly("size", [](const ccc::he::PyEncryptedVector& v) {
            return v.value->size();
        })
        .def_property_readonly("backend", [](const ccc::he::PyEncryptedVector& v) {
            return v.value->backend_name();
        });

    py::class_<ccc::he::PySealHE>(m, "SealHE")
        .def(py::init<const ccc::he::HEConfig&>(), py::arg("config") = ccc::he::HEConfig{})
        .def("encrypt", &ccc::he::PySealHE::encrypt)
        .def("decrypt", &ccc::he::PySealHE::decrypt)
        .def("add", &ccc::he::PySealHE::add)
        .def("sub", &ccc::he::PySealHE::sub)
        .def("mul", &ccc::he::PySealHE::mul)
        .def("add_plain", &ccc::he::PySealHE::add_plain)
        .def("sub_plain", &ccc::he::PySealHE::sub_plain)
        .def("mul_plain", &ccc::he::PySealHE::mul_plain)
        .def("rotate", &ccc::he::PySealHE::rotate)
        .def("polynomial_eval", &ccc::he::PySealHE::polynomial_eval)
        .def("reciprocal", &ccc::he::PySealHE::reciprocal)
        .def("divide", &ccc::he::PySealHE::divide)
        .def("log", &ccc::he::PySealHE::log)
        .def("sigmoid", &ccc::he::PySealHE::sigmoid)
        .def("compare_greater", &ccc::he::PySealHE::compare_greater)
        .def("entropy", &ccc::he::PySealHE::entropy)
        .def("information_gain", &ccc::he::PySealHE::information_gain)
        .def("sum_slots", &ccc::he::PySealHE::sum_slots)
        .def_property_readonly("slot_count", &ccc::he::PySealHE::slot_count);

    py::class_<ccc::he::PyHelibHE>(m, "HelibHE")
        .def(py::init<const ccc::he::HEConfig&>(), py::arg("config") = ccc::he::HEConfig{})
        .def("encrypt", &ccc::he::PyHelibHE::encrypt)
        .def("decrypt", &ccc::he::PyHelibHE::decrypt)
        .def("add", &ccc::he::PyHelibHE::add)
        .def("sub", &ccc::he::PyHelibHE::sub)
        .def("mul", &ccc::he::PyHelibHE::mul)
        .def("add_plain", &ccc::he::PyHelibHE::add_plain)
        .def("sub_plain", &ccc::he::PyHelibHE::sub_plain)
        .def("mul_plain", &ccc::he::PyHelibHE::mul_plain)
        .def("rotate", &ccc::he::PyHelibHE::rotate)
        .def("polynomial_eval", &ccc::he::PyHelibHE::polynomial_eval)
        .def("reciprocal", &ccc::he::PyHelibHE::reciprocal)
        .def("divide", &ccc::he::PyHelibHE::divide)
        .def("log", &ccc::he::PyHelibHE::log)
        .def("sigmoid", &ccc::he::PyHelibHE::sigmoid)
        .def("compare_greater", &ccc::he::PyHelibHE::compare_greater)
        .def("entropy", &ccc::he::PyHelibHE::entropy)
        .def("information_gain", &ccc::he::PyHelibHE::information_gain)
        .def("sum_slots", &ccc::he::PyHelibHE::sum_slots)
        .def_property_readonly("slot_count", &ccc::he::PyHelibHE::slot_count)
        .def("run_linear_regression", &ccc::he::PyHelibHE::run_linear_regression, "Run encrypted linear regression")
        .def("benchmark_run_linear_regression", &ccc::he::PyHelibHE::benchmark_run_linear_regression, "Benchmark encrypted linear regression");

    ccc::tfhe::init_tfhe_bindings(m);
}

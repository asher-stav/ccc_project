import math

from ccc_he import HelibHE


def close(actual, expected, tolerance=2e-2):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert abs(a - e) < tolerance


def test_primitive_operations_examples():
    he = HelibHE()
    x = he.encrypt([0.2, 0.4, 0.6])
    y = he.encrypt([0.1, 0.2, 0.3])

    close(he.decrypt(he.add(x, y))[:3], [0.3, 0.6, 0.9])
    close(he.decrypt(he.sub(x, y))[:3], [0.1, 0.2, 0.3])
    close(he.decrypt(he.mul(x, y))[:3], [0.02, 0.08, 0.18])
    
    # HElib padding might be necessary if sizes are different, but we slice [:3] 
    # to compare against expected values. Wait, our C++ wrapper resizes plain vectors.
    close(he.decrypt(he.add_plain(x, [1.0]))[:3], [1.2, 1.4, 1.6])
    close(he.decrypt(he.sub_plain(x, [0.1]))[:3], [0.1, 0.3, 0.5])
    close(he.decrypt(he.mul_plain(x, [2.0]))[:3], [0.4, 0.8, 1.2])

    rotated = he.decrypt(he.rotate(x, 1))
    close(rotated[:2], [0.4, 0.6])


def test_polynomial_division_log_and_sigmoid_examples():
    he = HelibHE()

    x = he.encrypt([0.5, 1.0])
    polynomial = he.polynomial_eval(x, [1.0, 2.0, 3.0])
    close(he.decrypt(polynomial)[:2], [1.0 + 2.0 * 0.5 + 3.0 * 0.25, 6.0], tolerance=5e-2)

    denominator = he.encrypt([1.0, 1.25])
    reciprocal = he.decrypt(he.reciprocal(denominator))
    assert abs(reciprocal[0] - 1.0) < 8e-2
    assert abs(reciprocal[1] - 0.8) < 2e-1

    numerator = he.encrypt([0.5, 1.0])
    quotient = he.decrypt(he.divide(numerator, denominator))
    assert abs(quotient[0] - 0.5) < 8e-2
    assert abs(quotient[1] - 0.8) < 2e-1

    log_values = he.decrypt(he.log(he.encrypt([0.8, 1.0])))
    assert abs(log_values[0] - math.log(0.8)) < 5e-2
    assert abs(log_values[1]) < 2e-2

    sigmoid_values = he.decrypt(he.sigmoid(he.encrypt([-0.5, 0.0, 0.5])))
    assert sigmoid_values[0] < 0.5
    assert abs(sigmoid_values[1] - 0.5) < 2e-2
    assert sigmoid_values[2] > 0.5


def test_soft_comparison_example():
    he = HelibHE()
    x = he.encrypt([0.8, 0.1])
    y = he.encrypt([0.2, 0.7])

    compared = he.decrypt(he.compare_greater(x, y))
    assert compared[0] > 0.5
    assert compared[1] < 0.5


def test_entropy_and_information_gain_examples():
    he = HelibHE()
    p0 = he.encrypt([0.5, 0.8])
    p1 = he.encrypt([0.5, 0.2])

    entropy = he.decrypt(he.entropy([p0, p1]))
    assert entropy[0] > 0
    assert entropy[1] > 0
    assert entropy[0] > entropy[1]

    parent_entropy = he.entropy([he.encrypt([0.5]), he.encrypt([0.5])])
    left_entropy = he.entropy([he.encrypt([0.8]), he.encrypt([0.2])])
    right_entropy = he.entropy([he.encrypt([0.6]), he.encrypt([0.4])])
    left_weight = he.encrypt([0.4])
    right_weight = he.encrypt([0.6])

    information_gain = he.decrypt(
        he.information_gain(
            parent_entropy,
            [left_weight, right_weight],
            [left_entropy, right_entropy],
        )
    )
    assert information_gain[0] > 0


def test_sum_slots_and_linear_regression_inference_example():
    he = HelibHE()

    # Encrypted inference for: y = bias + 0.5*x1 - 1.2*x2 + 2.0*x3.
    features = [0.2, 0.5, 0.1]
    weights = [0.5, -1.2, 2.0]
    bias = 0.3

    encrypted_features = he.encrypt(features)
    prediction = he.run_linear_regression(
        encrypted_features,
        weights,
        bias
    )

    decrypted_prediction = he.decrypt(prediction)[0]
    expected_prediction = bias + sum(w * x for w, x in zip(weights, features))
    assert abs(decrypted_prediction - expected_prediction) < 5e-2
    
def benchmark_linear_regression():
    he = HelibHE()
    
    features = [0.2, 0.3, 0.1, 1.4]
    weights = [0.3, 1, 54, 3.4]
    bias = 0.3
    iterations = 10
    
    encrypted_features = he.encrypt(features)
    time = he.benchmark_run_linear_regression(
        encrypted_features,
        weights,
        bias, 
        iterations
    )
    print("average time for encrypted linear regression:", time, "miliseconds.")

if __name__ == "__main__":
    benchmark_linear_regression()

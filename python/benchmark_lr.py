import sys
import os
import time
import logging
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import utils

LINEAR_REGRESSION_DATASET = "hetmengar/medical-insurance-cost-prediction"
LINEAR_REGRESSION_DATASET_FILE = "medical-charges.csv"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("benchmark_lr.log"),
        logging.StreamHandler()
    ]
)

# Add build directory to the path so we can import _cpp_real module
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
build_dir = os.path.join(project_root, 'cpp', 'build')
sys.path.append(build_dir)

try:
    import _cpp_real
except ImportError as e:
    logging.error(f"Could not import _cpp_real. Did you build it? Error: {e}")
    sys.exit(1)


def load_data():
    logging.info('Loading linear regression dataset...')
    df = utils.load_dataset(LINEAR_REGRESSION_DATASET, LINEAR_REGRESSION_DATASET_FILE)
    logging.info('Loaded dataset successfully')

    logging.info('Preprocessing dataset...')
    df['sex'] = LabelEncoder().fit_transform(df['sex'])
    df['region'] = LabelEncoder().fit_transform(df['region'])
    df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
    logging.info('Finished dataset preprocessing')

    return df


def benchmark_sklearn_lr(X_train, y_train, X_test, y_test):
    name = "LRSklearn"
    logging.info(f"--- Benchmarking {name} ---")

    start_init = time.perf_counter()
    lr = LinearRegression()
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} initialization time: {init_time:.4f} seconds")
    
    lr.fit(X_train, y_train)

    start_inf = time.perf_counter()
    preds = lr.predict(X_test)
    end_inf = time.perf_counter()
    avg_inf_time = (end_inf - start_inf) / len(X_test)
    logging.info(f"{name} mean inference time: {avg_inf_time:.4f} seconds")

    mse = mean_squared_error(y_test, preds)
    logging.info(f'{name} MSE: {mse:.4f}')

    weights = lr.coef_.tolist()
    bias = float(np.atleast_1d(lr.intercept_)[0])
    logging.info(f"Extracted LR Weights: {weights}, Bias: {bias}")

    results = {
        "model": name,
        "mse": mse,
        "avg_encryption_time": None,
        "init_time": init_time,
        "avg_decryption_time": None,
        "avg_inference_time": avg_inf_time
    }

    logging.info(f"Finished {name} benchmarking")

    return weights, bias, results


def benchmark_model(name, init_func, encrypt_func, predict_func, 
                    decrypt_func, X_test, y_test, kwargs_predict, kwargs_decrypt):
    logging.info(f"--- Benchmarking {name} ---")
    
    start_init = time.perf_counter()
    server = init_func()
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} initialization time: {init_time:.4f} seconds")
    
    encryption_times = []
    inference_times = []
    decryption_times = []
    preds = []
    
    for q in X_test:
        start_enc = time.perf_counter()
        enc_q = encrypt_func(server, q)
        end_enc = time.perf_counter()
        encryption_times.append(end_enc - start_enc)
        
        start_inf = time.perf_counter()
        enc_res = predict_func(server, enc_q, **kwargs_predict)
        end_inf = time.perf_counter()
        inference_times.append(end_inf - start_inf)
        
        start_dec = time.perf_counter()
        res = decrypt_func(server, enc_res, **kwargs_decrypt)
        end_dec = time.perf_counter()
        decryption_times.append(end_dec - start_dec)
        
        preds.append(res[0])
        
    avg_enc_time = np.mean(encryption_times)
    avg_inf_time = np.mean(inference_times)
    avg_dec_time = np.mean(decryption_times)
    mse = mean_squared_error(y_test, preds)

    logging.info(f"{name} mean encryption time: {avg_enc_time:.4f} seconds")
    logging.info(f"{name} mean inference time: {avg_inf_time:.4f} seconds")
    logging.info(f"{name} mean decryption time: {avg_dec_time:.4f} seconds")
    logging.info(f'{name} MSE: {mse:.4f}')
    
    return {
        "model": name,
        "mse": mse,
        "init_time": init_time,
        "avg_encryption_time": avg_enc_time,
        "avg_inference_time": avg_inf_time,
        "avg_decryption_time": avg_dec_time
    }

def main():
    df = load_data()

    logging.info('Splitting dataset to train and test')
    X, y = utils.get_X_y(df, 'charges')
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    logging.info(f"Train size: {len(X_train)} Test size: {len(X_test)}")
    
    weights, bias, sklearn_results = benchmark_sklearn_lr(X_train, y_train, X_test, y_test)

    X_test = X_test.values.tolist()
    y_test = y_test.values.tolist()

    results = [sklearn_results]

    # Benchmark SEAL Linear Regression
    res = benchmark_model(
        "LRSealWrapper",
        init_func=lambda: _cpp_real.LRSealWrapper(),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        X_test=X_test,
        y_test=y_test,
        kwargs_predict={'weights': weights, 'bias': bias},
        kwargs_decrypt={}
    )
    results.append(res)
    
    # Benchmark HElib Linear Regression
    res = benchmark_model(
        "LRHelibWrapper",
        init_func=lambda: _cpp_real.LRHelibWrapper(),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        X_test=X_test,
        y_test=y_test,
        kwargs_predict={'weights': weights, 'bias': bias},
        kwargs_decrypt={}
    )
    results.append(res)

    results_path = utils.save_results(results, 'linear_regression.csv')
    logging.info(f"Linear Regression benchmark complete. Results saved to {results_path} and benchmark_lr.log")
    
if __name__ == "__main__":
    main()

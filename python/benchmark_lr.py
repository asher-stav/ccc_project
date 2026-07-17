import sys
import os
import time
import logging
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import utils

LINEAR_REGRESSION_DATASET = "hetmengar/medical-insurance-cost-prediction"
LINEAR_REGRESSION_DATSET_FILE = "medical-charges.csv"


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("benchmark_logs.txt"),
        logging.StreamHandler()
    ]
)

# Add the build directory to the path so we can import the _cpp_real module
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
build_dir = os.path.join(project_root, 'cpp', 'build')
sys.path.append(build_dir)

try:
    import _cpp_real
except ImportError as e:
    logging.error(f"Could not import _cpp_real, skipping tests. Did you build it? Error: {e}")
    sys.exit(1)


def load_data():
    logging.info('Loading linear regression dataset...')
    df = utils.load_dataset(LINEAR_REGRESSION_DATASET, LINEAR_REGRESSION_DATSET_FILE)
    logging.info('Loaded dataset successfully')

    logging.info('Preprocessing dataset...')
    df['sex'] = LabelEncoder().fit_transform(df['sex'])
    df['region'] = LabelEncoder().fit_transform(df['region'])
    df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
    logging.info('Finished dataset preprocessing')

    return df


def benchmark_sklearn_lr(X_train, y_train, X_test, y_test):
    logging.info(f"--- Benchmarking Scikit-Learn Linear Regression ---")

    start_init = time.perf_counter()
    lr = LinearRegression()
    end_init = time.perf_counter()
    init_time = end_init - start_init
    
    lr.fit(X_train, y_train)

    start_inf = time.perf_counter()
    preds = lr.predict(X_test)
    end_inf = time.perf_counter()

    avg_inf_time = (end_inf - start_inf) / len(X_test)
    mse = mean_squared_error(y_test, preds)
    logging.info(f'Scikit-Learn Linear Regression MSE: {mse:.4f}')

    weights = lr.coef_.tolist()
    bias = float(np.atleast_1d(lr.intercept_)[0])
    logging.info(f"Extracted LR Weights: {weights}, Bias: {bias}")

    results = {
        "model": "sklearn_lr",
        "mse": mse,
        "init_time_sec": init_time,
        "avg_inf_time_": avg_inf_time
    }

    return weights, bias, results


# ---------------------------------------------------------
# Benchmarking Engine
# ---------------------------------------------------------
def benchmark_model(name, init_func, encrypt_func, predict_func, decrypt_func, X_test, y_test, kwargs_predict, kwargs_decrypt):
    logging.info(f"--- Benchmarking {name} ---")
    
    # Measure Initialization time
    start_init = time.perf_counter()
    server = init_func()
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} Initialization Time: {init_time:.4f} seconds")
    
    # Measure Inference per query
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

        server.decrypt(enc_res)
        
        start_dec = time.perf_counter()
        res = decrypt_func(server, enc_res, **kwargs_decrypt)
        end_dec = time.perf_counter()
        decryption_times.append(end_dec - start_dec)
        
        preds.append(res[0])
        
    avg_enc_time = np.mean(encryption_times)
    avg_inf_time = np.mean(inference_times)
    avg_dec_time = np.mean(decryption_times)

    # print(preds)
    print(f'{mean_squared_error(y_test, preds):.4f}')
    
    logging.info(f"{name} Encrypt Time: {avg_enc_time:.4f}s, Inference Time: {avg_inf_time:.4f}s, Decrypt Time: {avg_dec_time:.4f}s")
    
    return {
        "Model": name,
        "Init_Time_sec": init_time,
        "Avg_Encryption_Time_sec": avg_enc_time,
        "Avg_Inference_Time_sec": avg_inf_time,
        "Avg_Decryption_Time_sec": avg_dec_time
    }

def main():
    df = load_data()

    logging.info('Splitting dataset to train and test')
    X, y = utils.get_X_y(df, 'charges')
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    
    weights, bias, sklearn_results = benchmark_sklearn_lr(X_train, y_train, X_test, y_test)

    X_test = X_test.values.tolist()
    y_test = y_test.values.tolist()

    # parser = argparse.ArgumentParser(description="Benchmark HE models with custom datasets")
    # parser.add_argument("--lr-data", type=str, help="Path to CSV for Linear Regression (last column is target)")
    # args = parser.parse_args()

    # # Load custom datasets if provided
    # X_lr, y_lr = None, None
    # lr_queries = None
    # if args.lr_data and os.path.exists(args.lr_data):
    #     df_lr = pd.read_csv(args.lr_data)
    #     X_lr = df_lr.iloc[:, :-1].values
    #     y_lr = df_lr.iloc[:, -1].values
    #     lr_queries = X_lr[:5].tolist()
    #     input_dim = X_lr.shape[1]
    # else:
    #     input_dim = 4
    #     lr_queries = [list(np.random.rand(4)) for _ in range(5)]

    # 1. Train models & extract
    # lr_weights, lr_bias = train_and_extract_lr(input_dim=input_dim, X_train=X_lr, y_train=y_lr)

    results = []

    # 2. Benchmark Linear Regression SEAL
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
    
    # 3. Benchmark Linear Regression HElib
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
    
    df = pd.DataFrame(results)
    excel_path = "benchmark_results.xlsx"
    df.to_excel(excel_path, index=False)
    logging.info(f"Benchmarking complete. Results saved to {excel_path} and benchmark_logs.txt")
    
if __name__ == "__main__":
    main()

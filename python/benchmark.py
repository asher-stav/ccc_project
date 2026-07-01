import sys
import os
import time
import logging
import pandas as pd
import numpy as np

import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier
import argparse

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

# ---------------------------------------------------------
# PyTorch Logistic Regression Extraction
# ---------------------------------------------------------
class LogisticRegressionTorch(nn.Module):
    def __init__(self, input_dim):
        super(LogisticRegressionTorch, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
        
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

def train_and_extract_lr(input_dim=4, X_train=None, y_train=None):
    logging.info("Training PyTorch Logistic Regression model...")
    if X_train is not None and y_train is not None:
        X = torch.tensor(X_train, dtype=torch.float32)
        y = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        input_dim = X.shape[1]
    else:
        # Dummy training data
        logging.info("No LR data provided, using dummy data.")
        X = torch.randn(100, input_dim)
        y = torch.randint(0, 2, (100, 1)).float()
    
    model = LogisticRegressionTorch(input_dim)
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    for _ in range(50): # Fast training
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
    # Extract weights and bias
    weights = model.linear.weight.detach().numpy()[0].tolist()
    bias = model.linear.bias.detach().item()
    logging.info(f"Extracted LR Weights: {weights}, Bias: {bias}")
    return weights, bias

# ---------------------------------------------------------
# Scikit-Learn Decision Tree Extraction
# ---------------------------------------------------------
def train_and_extract_dt(max_depth=2, X_train=None, y_train=None):
    logging.info("Training Scikit-Learn Decision Tree model...")
    if X_train is not None and y_train is not None:
        X = X_train
        y = y_train
    else:
        # Dummy training data
        logging.info("No DT data provided, using dummy data.")
        np.random.seed(42)
        X = np.random.rand(100, 2) * 200 - 100 # Features between -100 and 100
        y = np.random.randint(0, 4, 100) # 4 classes
    
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X, y)
    
    tree_ = clf.tree_
    nodes = []
    
    for i in range(tree_.node_count):
        if tree_.children_left[i] != tree_.children_right[i]: # Not a leaf
            feat = int(tree_.feature[i])
            thresh = float(tree_.threshold[i])
            left = int(tree_.children_left[i])
            right = int(tree_.children_right[i])
            nodes.append(_cpp_real.TreeNode.GreaterThan(feat, thresh, left, right))
        else: # Leaf
            leaf_val = tree_.value[i][0]
            leaf_class = int(np.argmax(leaf_val))
            nodes.append(_cpp_real.TreeNode.Leaf(leaf_class))
            
    return nodes

# ---------------------------------------------------------
# Benchmarking Engine
# ---------------------------------------------------------
def benchmark_model(name, init_func, encrypt_func, predict_func, decrypt_func, test_queries, kwargs_predict, kwargs_decrypt):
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
    
    for q in test_queries:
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
        
    avg_enc_time = np.mean(encryption_times)
    avg_inf_time = np.mean(inference_times)
    avg_dec_time = np.mean(decryption_times)
    
    logging.info(f"{name} Encrypt Time: {avg_enc_time:.4f}s, Inference Time: {avg_inf_time:.4f}s, Decrypt Time: {avg_dec_time:.4f}s")
    
    return {
        "Model": name,
        "Init_Time_sec": init_time,
        "Avg_Encryption_Time_sec": avg_enc_time,
        "Avg_Inference_Time_sec": avg_inf_time,
        "Avg_Decryption_Time_sec": avg_dec_time
    }

def main():
    parser = argparse.ArgumentParser(description="Benchmark HE models with custom datasets")
    parser.add_argument("--lr-data", type=str, help="Path to CSV for Logistic Regression (last column is target)")
    parser.add_argument("--dt-data", type=str, help="Path to CSV for Decision Tree (last column is target)")
    args = parser.parse_args()

    # Load custom datasets if provided
    X_lr, y_lr = None, None
    lr_queries = None
    if args.lr_data and os.path.exists(args.lr_data):
        df_lr = pd.read_csv(args.lr_data)
        X_lr = df_lr.iloc[:, :-1].values
        y_lr = df_lr.iloc[:, -1].values
        lr_queries = X_lr[:5].tolist()
        input_dim = X_lr.shape[1]
    else:
        input_dim = 4
        lr_queries = [list(np.random.rand(4)) for _ in range(5)]

    X_dt, y_dt = None, None
    dt_queries = None
    dt_bool_queries = None
    if args.dt_data and os.path.exists(args.dt_data):
        df_dt = pd.read_csv(args.dt_data)
        X_dt = df_dt.iloc[:, :-1].values
        y_dt = df_dt.iloc[:, -1].values
        dt_queries = X_dt[:5].tolist()
        dt_bool_queries = np.abs(X_dt[:5]).astype(float).tolist()
    else:
        dt_queries = [list(np.random.rand(2) * 200 - 100) for _ in range(5)]
        dt_bool_queries = [list(np.abs(np.random.randint(0, 255, size=2)).astype(float)) for _ in range(5)]

    # 1. Train models & extract
    lr_weights, lr_bias = train_and_extract_lr(input_dim=input_dim, X_train=X_lr, y_train=y_lr)
    dt_nodes = train_and_extract_dt(max_depth=2, X_train=X_dt, y_train=y_dt)
    
    # Dummy leaf classes for DT (4 classes, one-hot encoded)
    leaf_classes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]

    results = []

    # 2. Benchmark Logistic Regression SEAL
    res = benchmark_model(
        "LRSealWrapper",
        init_func=lambda: _cpp_real.LRSealWrapper(),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=lr_queries,
        kwargs_predict={'weights': lr_weights, 'bias': lr_bias},
        kwargs_decrypt={}
    )
    results.append(res)
    
    # 3. Benchmark Logistic Regression HElib
    res = benchmark_model(
        "LRHelibWrapper",
        init_func=lambda: _cpp_real.LRHelibWrapper(),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=lr_queries,
        kwargs_predict={'weights': lr_weights, 'bias': lr_bias},
        kwargs_decrypt={}
    )
    results.append(res)
    
    # 4. Benchmark Decision Tree SEAL
    res = benchmark_model(
        "DTSealWrapper",
        init_func=lambda: _cpp_real.DTSealWrapper(dt_nodes),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=dt_queries,
        kwargs_predict={'leaf_classes': leaf_classes},
        kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    )
    results.append(res)
    
    # 5. Benchmark Decision Tree HElib
    res = benchmark_model(
        "DTHelibWrapper",
        init_func=lambda: _cpp_real.DTHelibWrapper(dt_nodes),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=dt_queries,
        kwargs_predict={'leaf_classes': leaf_classes},
        kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    )
    results.append(res)
    
    # 6. Benchmark Decision Tree HElib (Boolean)
    res = benchmark_model(
        "DTHelibBooleanWrapper",
        init_func=lambda: _cpp_real.DTHelibBooleanWrapper(dt_nodes),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=dt_bool_queries,
        kwargs_predict={'leaf_classes': leaf_classes},
        kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    )
    results.append(res)
    
    # 7. Benchmark Decision Tree TFHE
    res = benchmark_model(
        "DTTFHEWrapper",
        init_func=lambda: _cpp_real.DTTFHEWrapper(dt_nodes, 8),
        encrypt_func=lambda server, q: server.encrypt(q),
        predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
        decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
        test_queries=dt_bool_queries,
        kwargs_predict={'leaf_classes': leaf_classes},
        kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    )
    results.append(res)
    
    # 8. Export results to Excel
    df = pd.DataFrame(results)
    excel_path = "benchmark_results.xlsx"
    df.to_excel(excel_path, index=False)
    logging.info(f"Benchmarking complete. Results saved to {excel_path} and benchmark_logs.txt")

if __name__ == "__main__":
    main()

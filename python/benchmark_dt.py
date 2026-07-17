import sys
import os
import time
import logging
import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import utils

DECISION_TREE_DATASET = "iamsouravbanerjee/heart-attack-prediction-dataset"
DECISION_TREE_DATASET_FILE = "heart_attack_prediction_dataset.csv"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("benchmark_dt.log"),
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
    logging.error(f"Could not import _cpp_real, skipping tests. Did you build it? Error: {e}")
    sys.exit(1)


def load_data():
    logging.info('Loading decision tree dataset...')
    df = utils.load_dataset(DECISION_TREE_DATASET, DECISION_TREE_DATASET_FILE)
    logging.info('Loaded dataset successfully')

    logging.info('Preprocessing dataset...')
    df = df.drop('Patient ID', axis=1)
    categorial_columns = ['Sex', 'Blood Pressure', 'Diet', 'Country',
                          'Continent', 'Hemisphere']
    
    df[categorial_columns] = OrdinalEncoder().fit_transform(df[categorial_columns])
    logging.info('Finished dataset preprocessing')

    return df


def benchmark_sklearn_dt(X_train, y_train, X_test, y_test, max_depth=None):
    name = "DTSklearn"
    logging.info(f"--- Benchmarking {name} ---")

    start_init = time.perf_counter()
    model = DecisionTreeClassifier(max_depth=max_depth)
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} initialization time: {init_time:.4f} seconds")
    
    model.fit(X_train, y_train)

    start_inf = time.perf_counter()
    preds = model.predict(X_test)
    end_inf = time.perf_counter()
    avg_inf_time = (end_inf - start_inf) / len(X_test)
    logging.info(f"{name} mean inference time: {avg_inf_time:.4f} seconds")

    accuracy = accuracy_score(y_test, preds)
    logging.info(f'{name} accuracy: {accuracy:.4f}')

    results = {
        "model": name,
        "accuracy": accuracy,
        "avg_encryption_time": None,
        "init_time": init_time,
        "avg_decryption_time": None,
        "avg_inference_time": avg_inf_time
    }

    tree = model.tree_
    nodes = []
    
    for i in range(tree.node_count):
        # current node isn't a leaf
        if tree.children_left[i] != tree.children_right[i]:
            feat = int(tree.feature[i])
            thresh = float(tree.threshold[i])
            left = int(tree.children_left[i])
            right = int(tree.children_right[i])
            nodes.append(_cpp_real.TreeNode.GreaterThan(feat, thresh, left, right))
        # current node is a leaf
        else:
            leaf_val = tree.value[i][0]
            leaf_class = int(np.argmax(leaf_val))
            nodes.append(_cpp_real.TreeNode.Leaf(leaf_class))
    
    logging.info(f"Finished {name} benchmarking")

    return nodes, results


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
    df = load_data()

    logging.info('Splitting dataset to train and test')
    X, y = utils.get_X_y(df, 'Heart Attack Risk')
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    logging.info(f"Train size: {len(X_train)} Test size: {len(X_test)}")

    num_classes = len(y.unique())
    dt_nodes, sklearn_results = benchmark_sklearn_dt(X_train, y_train, X_test, y_test)
    
    leaf_classes = np.eye(num_classes).tolist()
    results = [sklearn_results]
    
    # 4. Benchmark Decision Tree SEAL
    # res = benchmark_model(
    #     "DTSealWrapper",
    #     init_func=lambda: _cpp_real.DTSealWrapper(dt_nodes),
    #     encrypt_func=lambda server, q: server.encrypt(q),
    #     predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
    #     decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
    #     test_queries=dt_queries,
    #     kwargs_predict={'leaf_classes': leaf_classes},
    #     kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    # )
    # results.append(res)
    
    # # 5. Benchmark Decision Tree HElib
    # res = benchmark_model(
    #     "DTHelibWrapper",
    #     init_func=lambda: _cpp_real.DTHelibWrapper(dt_nodes),
    #     encrypt_func=lambda server, q: server.encrypt(q),
    #     predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
    #     decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
    #     test_queries=dt_queries,
    #     kwargs_predict={'leaf_classes': leaf_classes},
    #     kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    # )
    # results.append(res)
    
    # # 6. Benchmark Decision Tree HElib (Boolean)
    # res = benchmark_model(
    #     "DTHelibBooleanWrapper",
    #     init_func=lambda: _cpp_real.DTHelibBooleanWrapper(dt_nodes),
    #     encrypt_func=lambda server, q: server.encrypt(q),
    #     predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
    #     decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
    #     test_queries=dt_bool_queries,
    #     kwargs_predict={'leaf_classes': leaf_classes},
    #     kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    # )
    # results.append(res)
    
    # # 7. Benchmark Decision Tree TFHE
    # res = benchmark_model(
    #     "DTTFHEWrapper",
    #     init_func=lambda: _cpp_real.DTTFHEWrapper(dt_nodes, 8),
    #     encrypt_func=lambda server, q: server.encrypt(q),
    #     predict_func=lambda server, enc_q, **kwargs: server.predict(enc_q, **kwargs),
    #     decrypt_func=lambda server, enc_res, **kwargs: server.decrypt(enc_res, **kwargs),
    #     test_queries=dt_bool_queries,
    #     kwargs_predict={'leaf_classes': leaf_classes},
    #     kwargs_decrypt={'num_classes': len(leaf_classes[0])}
    # )
    # results.append(res)
    
    # df = pd.DataFrame(results)
    # excel_path = "benchmark_results.xlsx"
    # df.to_excel(excel_path, index=False)
    # logging.info(f"Benchmarking complete. Results saved to {excel_path} and benchmark_logs.txt")
    
if __name__ == "__main__":
    main()

import sys
import os
import time
import logging
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split

import utils

DECISION_TREE_DATASET = "iamsouravbanerjee/heart-attack-prediction-dataset"
DECISION_TREE_DATASET_FILE = "heart_attack_prediction_dataset.csv"

MODEL_COLORS = {
    "DTSklearn": "#4D4D4D",
    "DTSealWrapper": "#E6AB02",
    "DTHelibWrapper": "#377EB8",
    "DTHelibBooleanWrapper": "#4DAF4A",
    "DTTFHEWrapper": "#984EA3",
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("benchmark_dt_depth.log"),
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
    logging.info('Loading decision tree dataset...')
    df = utils.load_dataset(DECISION_TREE_DATASET, DECISION_TREE_DATASET_FILE)
    logging.info('Loaded dataset successfully')

    logging.info('Preprocessing dataset...')
    df = df.drop('Patient ID', axis=1)
    categorial_columns = ['Sex', 'Blood Pressure', 'Diet', 'Country',
                          'Continent', 'Hemisphere']
    
    df[categorial_columns] = OrdinalEncoder().fit_transform(df[categorial_columns])
    df = df.astype(float)
    logging.info('Finished dataset preprocessing')

    return df


def benchmark_sklearn_dt(X_train, y_train, benchmark_samples, max_depth):
    name = "DTSklearn"
    logging.info(f"--- Benchmarking {name} with Depth {max_depth} ---")

    start_init = time.perf_counter()
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} initialization time: {init_time:.4f} seconds")
    
    model.fit(X_train, y_train)

    start_inf = time.perf_counter()
    model.predict(benchmark_samples)
    end_inf = time.perf_counter()
    avg_inf_time = (end_inf - start_inf) / len(benchmark_samples)
    logging.info(f"{name} mean inference time: {avg_inf_time:.4f} seconds")

    results = {
        "model": name,
        "depth": model.get_depth(),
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


def benchmark_model(name, init_func, benchmark_samples, depth):
    logging.info(f"--- Benchmarking {name} with Depth {depth} ---")
    
    start_init = time.perf_counter()
    server = init_func()
    end_init = time.perf_counter()
    init_time = end_init - start_init
    logging.info(f"{name} initialization time: {init_time:.4f} seconds")
    
    encryption_times = []
    inference_times = []
    decryption_times = []

    for q in benchmark_samples:
        start_enc = time.perf_counter()
        enc_q = server.encrypt(q)
        end_enc = time.perf_counter()
        encryption_times.append(end_enc - start_enc)
        start_inf = time.perf_counter()
        enc_res = server.predict(enc_q)
        end_inf = time.perf_counter()
        inference_times.append(end_inf - start_inf)
        
        start_dec = time.perf_counter()
        server.decrypt(enc_res)
        end_dec = time.perf_counter()
        decryption_times.append(end_dec - start_dec)
        
    avg_enc_time = np.mean(encryption_times)
    avg_inf_time = np.mean(inference_times)
    avg_dec_time = np.mean(decryption_times)

    logging.info(f"{name} mean encryption time: {avg_enc_time:.4f} seconds")
    logging.info(f"{name} mean inference time: {avg_inf_time:.4f} seconds")
    logging.info(f"{name} mean decryption time: {avg_dec_time:.4f} seconds")
    
    return {
        "model": name,
        "depth": depth,
        "init_time": init_time,
        "avg_encryption_time": avg_enc_time,
        "avg_inference_time": avg_inf_time,
        "avg_decryption_time": avg_dec_time
    }


def plot_results(results, output_dir):
    df = pd.DataFrame(results)

    metrics = [
        ("init_time", "Initialization Time (sec)"),
        ("avg_encryption_time", "Average Encryption Time (sec)"),
        ("avg_inference_time", "Average Inference Time (sec)"),
        ("avg_decryption_time", "Average Decryption Time (sec)"),
    ]

    for metric, title in metrics:
        metric_df = df.loc[df[metric].notna(), ["model", "depth", metric]]
        if metric_df.empty:
            continue

        plt.figure(figsize=(10, 6))
        for model in metric_df["model"].drop_duplicates():
            model_df = metric_df[metric_df["model"] == model].sort_values("depth")
            plt.plot(
                model_df["depth"],
                model_df[metric],
                marker="o",
                linewidth=2,
                color=MODEL_COLORS.get(model),
                label=model,
            )

        plt.xlabel("Decision Tree Depth")
        plt.ylabel(title)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plot_path = output_dir / f"depth_benchmark_{metric}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()

        logging.info(f"Saved plot to {plot_path}")


def main():
    df = load_data()

    logging.info('Splitting dataset to train and test')
    X, y = utils.get_X_y(df, 'Heart Attack Risk')
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    logging.info(f"Train size: {len(X_train)} Test size: {len(X_test)}")

    num_classes = len(y.unique())
    N = 10
    benchmark_samples = X_test[:N]
    benchmark_samples_list = benchmark_samples.values.tolist()

    min_depth = 2
    max_depth = 6

    reached_max = {
        "DTSealWrapper": False,
        "DTHelibWrapper": False,
        "DTHelibBooleanWrapper": False,
        "DTTFHEWrapper": False
    }

    results = []
    prev_depth = -1

    for depth in range(min_depth, max_depth + 1):
        dt_nodes, sklearn_results = benchmark_sklearn_dt(X_train, y_train, benchmark_samples, depth)
        actual_depth = sklearn_results["depth"]
        # Stop benchmark if the actual depth did not increase
        if actual_depth <= prev_depth:
            break

        results.append(sklearn_results)
        
        # Benchmark SEAL Decision Tree
        try:
            if not reached_max["DTSealWrapper"]:
                res = benchmark_model(
                    "DTSealWrapper",
                    init_func=lambda: _cpp_real.DTSealWrapper(dt_nodes, num_classes),
                    benchmark_samples=benchmark_samples_list,
                    depth=actual_depth
                )
                results.append(res)
        except Exception as e:
            reached_max["DTSealWrapper"] = True
            logging.info(f"DTSealWrapper supports max depth of {prev_depth}. Error: {e}")
            
        # Benchmark HElib Decision Tree
        try:
            if not reached_max["DTHelibWrapper"]:
                res = benchmark_model(
                    "DTHelibWrapper",
                    init_func=lambda: _cpp_real.DTHelibWrapper(dt_nodes, num_classes),
                    benchmark_samples=benchmark_samples_list,
                    depth=actual_depth
                )
                results.append(res)
        except Exception as e:
            reached_max["DTHelibWrapper"] = True
            logging.info(f"DTHelibWrapper supports max depth of {prev_depth}. Error: {e}")

        # Benchmark HElib (Boolean) Decision Tree
        try:
            if not reached_max["DTHelibBooleanWrapper"]:
                res = benchmark_model(
                    "DTHelibBooleanWrapper",
                    init_func=lambda: _cpp_real.DTHelibBooleanWrapper(dt_nodes, num_classes, num_bits=20),
                    benchmark_samples=benchmark_samples_list,
                    depth=actual_depth
                )
                results.append(res)
        except Exception as e:
            reached_max["DTHelibBooleanWrapper"] = True
            logging.info(f"DTHelibBooleanWrapper supports max depth of {prev_depth}. Error: {e}")
        
        # Benchmark TFHE Decision Tree
        try:
            if not reached_max["DTTFHEWrapper"]:
                res = benchmark_model(
                    "DTTFHEWrapper",
                    init_func=lambda: _cpp_real.DTTFHEWrapper(dt_nodes, num_classes, bit_size=20),
                    benchmark_samples=benchmark_samples_list,
                    depth=actual_depth
                )
                results.append(res)
        except Exception as e:
            reached_max["DTTFHEWrapper"] = True
            logging.info(f"DTTFHEWrapper supports max depth of {prev_depth}. Error: {e}")

        prev_depth = actual_depth
    
    results_path = utils.save_results(results, "depth_benchmark.csv")
    logging.info("Creating depth benchmark graphs")
    plot_results(results, Path(results_path).parent)
    logging.info("Created depth benchmark graphs")
    logging.info(f"Decision Tree benchmark complete. Results saved to {results_path} and benchmark_dt_depth.log")
    
if __name__ == "__main__":
    main()

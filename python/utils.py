import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
from pathlib import Path


def load_dataset(dataset, filepath):
    df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS,
                                dataset, filepath)
    return df

def get_X_y(df, target):
    X = df.loc[:, df.columns != target]
    y = df[target]
    return X, y

def save_results(results, filename):
    df = pd.DataFrame(results)
    
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    results_path = results_dir / filename

    df.to_csv(results_path, index=False)
    return results_path


import kagglehub
from kagglehub import KaggleDatasetAdapter


def load_dataset(dataset, filepath):
    df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS,
                                dataset, filepath)
    return df

def get_X_y(df, target):
    X = df.loc[:, df.columns != target]
    y = df[target]
    return X, y

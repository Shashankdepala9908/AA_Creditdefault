
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from .preprocess import build_preprocessor

def build_pipeline(X):
    preprocessor = build_preprocessor(X)
    clf = LogisticRegression(max_iter=200, n_jobs=None)  # n_jobs not available in all versions
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", clf),
    ])
    return pipe

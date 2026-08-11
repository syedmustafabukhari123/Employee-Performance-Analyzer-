import numpy as np
from app.ml.clustering import choose_k
def test_clustering_returns_valid_labels():
    X=np.array([[0,0],[.1,0],[5,5],[5.1,5]])
    model,metrics,best=choose_k(X,2,3)
    assert len(model.labels_)==4 and best["k"] in (2,3) and metrics

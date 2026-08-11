import numpy as np
from app.ml.pca_model import fit_pca, loading_summary
def test_pca_has_variance_and_loadings():
    X=np.array([[1,2,3],[2,4,5],[4,8,9],[3,6,7]],dtype=float)
    pca,full,cumulative,n=fit_pca(X,.9)
    assert n>=1 and len(full.explained_variance_ratio_)==3 and cumulative[-1] > .99
    assert "PC1" in loading_summary(pca,["a","b","c"])

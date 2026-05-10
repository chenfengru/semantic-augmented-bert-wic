# utils/lattice.py
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD # 建议换成 SVD

class LatticeEncoder:
    def __init__(self, dim=64):

        # Adding `stop_words` filters out meaningless words,
        # resulting in more accurate extraction of "concepts"

        self.vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')

        # TruncatedSVD provides better support for sparse matrices (Tf Idf)
        # and is often referred to as latent semantic analysis in NLP

        self.dim_reducer = TruncatedSVD(n_components=dim)

    def fit(self, texts):

        X = self.vectorizer.fit_transform(texts)
        self.dim_reducer.fit(X)

    def transform(self, texts):
        X = self.vectorizer.transform(texts)

        return self.dim_reducer.transform(X).astype(np.float32)
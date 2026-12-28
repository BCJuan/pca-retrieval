from pca_retrieval.utils import l2_normalization, l1_normalization, consine_similarity, dot_product
import numpy as np


def test_l2_normalization():
    a = np.random.rand((10))
    normalized, norm = l2_normalization(a)
    np_norm = np.linalg.norm(a, ord=2)
    np_normalized = a/np_norm
    np.testing.assert_almost_equal(normalized, np_normalized)
    np.testing.assert_almost_equal(norm, np_norm)


def test_l1_normalization():
    a = np.random.rand((10))
    normalized, norm = l1_normalization(a)
    np_norm = np.linalg.norm(a, ord=1)
    np_normalized = a/np_norm
    np.testing.assert_almost_equal(normalized, np_normalized)
    np.testing.assert_almost_equal(norm, np_norm)


def test_dot_product():
    a = np.random.rand((10))
    b = np.random.rand((10))
    np_result = np.dot(a, b)
    pred = dot_product(a, b)
    np.testing.assert_almost_equal(pred, np_result)


def test_cosine_similarity():
    a = np.random.rand((10))
    b = np.random.rand((10))
    np_result = np.dot(a, b) / (np.linalg.norm(a,ord=1)*np.linalg.norm(b, ord=1))
    pred = consine_similarity(a, b)
    np.testing.assert_almost_equal(pred, np_result)


def test_cosine_similarity_dot_product_equiv_after_norm():
    a = np.random.rand((10))
    b = np.random.rand((10))
    a_n, _ = l1_normalization(a)
    b_n, _ = l1_normalization(b)
    dot_result = dot_product(a_n, b_n)
    csim_result = consine_similarity(a_n, b_n)
    np.testing.assert_almost_equal(dot_result, csim_result)
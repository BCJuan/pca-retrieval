from collections.abc import Iterable
import math


def l1_normalization(vector: Iterable) -> tuple[Iterable, float]:
    norm = abs(sum(vector))
    return [i/norm for i in vector], norm


def l2_normalization(vector: Iterable) -> tuple[Iterable, float]:
    norm = math.sqrt(sum([i*i for i in vector]))
    return [i/norm for i in vector], norm


def dot_product(a: Iterable, b: Iterable):
    return sum([i*j for i,j in zip(a, b)])


def consine_similarity(a: Iterable, b: Iterable):
    _, a_norm = l1_normalization(a)
    _, b_norm = l1_normalization(b)
    return dot_product(a, b)/(b_norm*a_norm)
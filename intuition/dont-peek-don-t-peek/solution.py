import numpy as np

def listen(query, keys, position):
    query = np.asarray(query)
    keys = np.asarray(keys)

    scores = keys @ query
    visible_scores = scores[:position + 1]
    weights = np.exp(visible_scores)
    shares = weights / weights.sum()

    future_count = len(scores) - len(shares)
    return np.append(shares, np.zeros(future_count))

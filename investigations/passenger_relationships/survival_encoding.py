"""Use only explicit donor indices to compute neighbor survival statistics."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def encode(graph, targets, donors, labels):
    if np.intersect1d(targets, donors).size:
        raise ValueError("A target cannot supply its own outcome")
    mask = np.zeros(graph["Family"].shape[0])
    mask[donors] = 1
    outcomes = np.zeros_like(mask)
    outcomes[donors] = labels.loc[donors].to_numpy()
    values = {}
    for kind, matrix in graph.items():
        count = (matrix @ mask)[targets]
        total = (matrix @ outcomes)[targets]
        values[kind + "Known"] = count
        # Center unknown rates at 0.5. Counts distinguish this from a true tie.
        values[kind + "Rate"] = np.divide(total, count, out=np.full(len(count), .5),
                                         where=count > 0)
    return pd.DataFrame(values, index=targets)


def cross_fit(graph, train, validation, labels):
    if np.intersect1d(train, validation).size:
        raise ValueError("Outer folds overlap")
    inner = KFold(5, shuffle=True, random_state=42)
    chunks = [encode(graph, train[v], train[t], labels) for t, v in inner.split(train)]
    chunks.append(encode(graph, validation, train, labels))
    return pd.concat(chunks).sort_index()

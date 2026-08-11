import pandas as pd
from sklearn.datasets import make_classification

def getTestData(n_features=40, n_informative=10, n_redundant=10, n_samples=10000):

    trnsX, cont = make_classification(n_samples=n_samples, n_features=n_features,
        n_informative=n_informative, n_redundant=n_redundant, random_state=0,
        shuffle=False)

    df0 = pd.date_range(periods=n_samples, freq='B', end=pd.Timestamp.today())
    features, labels = pd.DataFrame(trnsX, index=df0), pd.Series(cont, index=df0).to_frame('bin')
    df0 = ['I_' + str(i) for i in range(n_informative)] + \
        ['R_' + str(i) for i in range(n_redundant)]
    df0 += ['N_' + str(i) for i in range(n_features - len(df0))]
    features.columns = df0
    labels['w'] = 1. / labels.shape[0]
    labels['t1'] = pd.Series(labels.index, index=labels.index)
    return features, labels
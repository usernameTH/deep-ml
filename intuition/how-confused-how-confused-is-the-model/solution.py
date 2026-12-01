import numpy as np

def perplexity(chances):
    # chances: the chance the model gave each actual next word
    # return how confused it was, as "like choosing among k words"
    log = np.log(chances)
    mean = np.mean(-log)
    return np.exp(mean) 



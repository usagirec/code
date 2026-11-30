import numpy as np

def softmax(logit):
    e = np.exp(logit-np.max(logit,axis=-1,keepdims=True))
    output = e/np.sum(e,axis=1,keepdims=True)
    return output

logit = np.random.randn(2,3)
print(softmax(logit))
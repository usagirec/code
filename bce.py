import numpy as np

def bce(y,p):
    eps=1e-14
    p = np.clip(p,eps,1-eps)
    output = -np.mean(y*np.log(p)+(1-y)*np.log(1-p),axis=1)
    return output

y = np.array([[1,0,1],[0,1,1]])
p = np.array([[0.8,0.1,0.9],[0.2,0.9,0.7]])
print(bce(y,p))
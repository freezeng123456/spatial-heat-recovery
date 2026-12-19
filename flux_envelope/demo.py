"""Single reproducible example. The data supplied to the estimator are y only."""
from study import input_data,source,cumul
from boundary import meanenv,boxshift
from envelope import evaluate
import numpy as np
def estimate(y):
    y=np.asarray(y,dtype=float)
    if y.ndim!=1 or not np.all(np.isfinite(y)) or len(y)<4 or len(y)%4: 
        raise ValueError('Use N finite normalized cell readings, with N divisible by 4.')
    b=cumul(source(len(y))-y)
    q=meanenv(boxshift(b))
    return evaluate(q)
if __name__=='__main__':
    y,J,_=input_data(('iid','boundlow',128,4,.02,925100,False))
    prediction=estimate(y)
    print('predicted heat = %.12f; fine reference = %.12f; relative error = %.5f%%'%
          (prediction,J,100*abs(prediction/J-1)))
    assert abs(prediction-.6535420443450828)<1e-8

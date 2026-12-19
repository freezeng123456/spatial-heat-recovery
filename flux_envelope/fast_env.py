from envelope import *
from boundary import boxshift
from pathlib import Path
import ctypes as C
hull=C.CDLL(str(Path(__file__).with_name('hull.so'))).envelope_c
Arr=np.ctypeslib.ndpointer(dtype=np.double,ndim=1,flags='C_CONTIGUOUS')
Int=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
hull.argtypes=[C.c_int,Arr,Arr,Arr,Arr,C.c_double,Int,Arr,Arr]
hull.restype=None
def one(b,up):
    n=len(b)+1
    t,phi,base=charts(n,CHI if up else CLO)
    out=np.empty(n-1)
    hull(n,t,np.ascontiguousarray(b,dtype=float),phi,base,1 if up else -1,
         np.empty(n+1,np.int32),np.empty(n+1),out)
    return out
def avg(b):
    return .5*(one(one(b,True),False)+one(one(b,False),True))
def estimate(y,K=22,reflect=True):
    b=cumul(source(len(y))-y)
    q=avg(boxshift(b) if reflect else b)
    return evaluate(q,K)

from methods import *
for n in [32,512,2048]:
    a=1.3+.9*np.cos(12*np.arange(1,n)/n)
    M=matrix(a)
    u=source(n)
    f=local_heat(a,u)
    for mode in ['clean','rhs','state']:
        for method in ['one','two','project']:
            v=noise_vector(u,np.sin(3*np.arange(n)/n),mode)
            result,b,x=compare(method,M,u,mode,v,None)
            print(n,mode,method, '%.3g %.3g %.3g %.3g'%(abs(result['value']-f),np.mean(abs(b-a)),result['state'],result['cpu']),result['extra'].get('status'),flush=True)

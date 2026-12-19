/* Same monotone stack as concave() in envelope.py. No API state. */
#include <stddef.h>
void envelope_c(int n, const double *x,const double *v,const double *phi,const double *base,
                double sign, int *js,double *g,double *out) {
    int p=0;
    for (int i=0;i<=n;i++){
        g[i]=i>0 && i<n?sign*(v[i-1]-base[i])/phi[i]:0.;
        while(p>=2){
            int j=js[p-2],k=js[p-1];
            if((g[k]-g[j])*(x[i]-x[k])>(g[i]-g[k])*(x[k]-x[j]))break;
            p--;
        }
        js[p++]=i;
    }
    for(int t=1;t<p;t++){
        int j=js[t-1],k=js[t];
        double slope=(g[k]-g[j])/(x[k]-x[j]);
        for(int i=j+1;i<k;i++)out[i-1]=base[i]+sign*phi[i]*(g[j]+slope*(x[i]-x[j]));
        if(k<n)out[k-1]=v[k-1];
    }
}

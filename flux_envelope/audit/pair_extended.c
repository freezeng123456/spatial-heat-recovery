/* Independent long double check for the 2:1 pair.
   cc -O3 -std=c11 pair_extended.c -lm -o pair_extended
   ./pair_extended > cn_extended.csv */
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <float.h>
typedef long double real;
static const real T=.08L,alpha=.025L;
static void solve(int n,const real *r,const real *w,real *x){
  x[0]*=r[0];
  for(int i=1;i<n;i++) x[i]=x[i]*r[i]+w[i-1]*x[i-1]*r[i]/r[i-1];
  for(int i=n-2;i>=0;i--) x[i]+=w[i]*x[i+1];
}
static void run(int N,int sign,real *cn,real *ran){
  int n=2*N,L=n/2,p=n/4;
  real h=1.L/n,b=sign*alpha,ga=acoshl(1+h*h/(2*T));
  real v=2*h*sinhl(ga*p)*sinhl(ga*(n-p))/(sinhl(ga)*sinhl(ga*n));
  real *buf=calloc((size_t)n*5,sizeof(real));
  if(!buf) abort();
  real *r=buf,*w=r+n,*x=w+n,*y=x+n,*tmp=y+n;
  real d=1;
  for(int i=0;i<n;i++){
    int j=i+1;
    real rho=(j%2)?(1-8*b*T)/(1+b/(N*(real)N)):1+b*(8*T+1/(N*(real)N)-(j==p?8*T*h/v:0));
    real c=j==n?0:T*n/rho;
    r[i]=1/(d+c); w[i]=c*r[i]; d=1+d*w[i];
    x[i]=i<p?2:0;
  }
  solve(n,r,w,x);
  for(int i=0;i<n;i++){y[i]=x[i]; x[i]=2*x[i]-(i<p?2:0);}
  solve(n,r,w,y);
  for(int it=1;it<L;it++) for(int m=0;m<=1;m++){
      real *u=m?y:x;
      for(int i=0;i<n;i++)tmp[i]=u[i];
      solve(n,r,w,tmp);
      for(int i=0;i<n;i++)u[i]=2*tmp[i]-u[i];
  }
  *cn=*ran=0;
  for(int i=0;i<p;i++){*cn+=x[i]; *ran+=y[i];}
  *cn*=2*h; *ran*=2*h;
  free(buf);
}
int main(void){
  fprintf(stderr,"long double mantissa bits: %d\n",LDBL_MANT_DIG);
  puts("N,n,dJ_CN,dJ_Ran,n_times_dJ_CN,dJ_Ran_scaled");
  for(int N=64;N<=4096;N*=2){
    real c1,c2,r1,r2;
    run(N,1,&c1,&r1);run(N,-1,&c2,&r2);
    printf("%d,%d,%.14Le,%.14Le,%.13Le,%.13Le\n",N,2*N,c1-c2,r1-r2,(c1-c2)*2*N,(r1-r2)*N*N/(2*alpha));
    fflush(stdout);
  }
  return 0;
}

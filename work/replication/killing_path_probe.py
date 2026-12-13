from math import *
def q1(s,q3,q4=20,a=.5,x0=1/12,x2=1/6):
 z=sqrt(a*(s+q4))*tanh(.75*sqrt((s+q4)/a)); b=0
 for l,q in [(.25-x2,q3),(x2-x0,0)]:
  k=sqrt((s+q)/a); C=cosh(l*k); S=sinh(l*k); B=z*S/(a*k)+C
  b=(b+(a*k*S+z*(C-1))/(s+q))/B
  z=(z*C+a*k*S)/B
 return z/b-s
def bisect(f,l,h):
 s=f(l)
 assert f(h)*s<0
 for _ in range(57):
  m=(l+h)/2
  if f(m)*s<=0:h=m
  else:l=m
 return (l+h)/2
q=bisect(lambda q:q1(25,q)-q1(12.5,q),4,5)
r=q1(12.5,q)
print(q,r)
def eigen(lam,a1):
 v,g=1.,0.
 norm=proj=0.
 for a,w,L,src in [(a1,r,1/12,1),(.5,0.,1/12,1),(.5,q,1/12,1),(.5,20.,.75,0)]:
  z=(w-lam)*L*L/a
  t=sqrt(abs(z))
  if z<0:C,S=cos(t),sin(t)/t
  elif z>0:C,S=cosh(t),sinh(t)/t
  else:C,S=1.,1.
  v1,g1=v*C+g*(L/a)*S, g*C+v*(w-lam)*L*S
  if w!=lam:
   norm+=(L*(v*v-g*g/(a*(w-lam)))+(v1*g1-v*g)/(w-lam))/2
   proj+=2*src*(g1-g)/(w-lam)
  v,g=v1,g1
 return g,proj**2/(norm+1e-99)
for a in (.5,2.):
 f=0.
 for l in range(270):
  if eigen(l,a)[0]*eigen(l+1,a)[0]<0:
   lam=bisect(lambda mu:eigen(mu,a)[0],l,l+1)
   g,p=eigen(lam,a)
   f+=p*exp(-.08*lam)
   print(a,lam,g,p,f)

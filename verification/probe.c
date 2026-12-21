#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
typedef int64_t id;
static inline void refresh(int n,id *s,double*x,double*t){
  memset(t,0,100*sizeof(double));
  for(int j=0;j<n;j++) t[s[j]]+=x[j];
}
int move(int n, int equal,id*s,id*o,double*w,double*x,id*loan,id*a,id*b,double*f, double*out, id*counts){
 double t[100];
 refresh(n,s,x,t);
 int j=0;
 for(int z=0;z<25000;z++){
   id p=a[z],q=b[z]; id l=loan[z];
   if(fabs(t[s[p]]-t[s[q]])<=1e-12*fmax(1.,fmax(t[s[p]],t[s[q]])))refresh(n,s,x,t);
   if((t[s[p]]>t[s[q]])!=equal){id tmp=p;p=q;q=tmp;}
   double d=f[z]*(equal?fmin(x[p],(t[s[p]]-t[s[q]])/2.):x[p]);
   double u=x[p]-d,v=x[q]+d;
   if(!(d>0 && u>0 && v>0 && u<x[p] && v>x[q])) continue;
   double total=0;
   for(id k=o[l];k<o[l+1];k++)total+=k==p?u:(k==q?v:x[k]);
   if(fabs(total-w[l])>1e-12*w[l]) continue;
   t[s[p]]+=u-x[p]; t[s[q]]+=v-x[q];
   x[p]=u; x[q]=v; j++;
   if(j%50==0) refresh(n,s,x,t);
   if(j%2000==0){
     memcpy(out+n*(j/2000-1),x,n*sizeof(double));counts[j/2000-1]=z+1;
     if(j==20000) return j;
   }
 }
 return j;
}
// Independently solve for shortfalls with the covered-loan identities, from opposite ends.
int verify(int n,id*s,id*b,id*k,double*x,double*base,double*resources,double*r,int high){
 double y[100],num[100],den[100];
 for(int i=0;i<100;i++)y[i]=high;
 for(int z=0;z<1000;z++){
  memcpy(num,resources,100*sizeof(double));memcpy(den,base,100*sizeof(double));
  for(int j=0;j<n;j++){
    double due=x[j]*y[k[j]];
    num[b[j]]-=due*y[s[j]];den[s[j]]+=due;
  }
  double change=0.;
  for(int i=0;i<100;i++){
     double gap=fmax(0.,(den[i]-num[i])/den[i]);
     if(!isfinite(gap)||gap>1.)return -2;
     double err=fabs(gap-y[i]);
     if(err>change)change=err;
     y[i]=gap;
  }
  if(change<=2.e-15){
    for(int i=0;i<100;i++) r[i]=1.-y[i];
    return z+1;
  }
 }
 return -1;
}

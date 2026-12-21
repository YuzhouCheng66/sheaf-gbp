#include <algorithm>
#include <cmath>
#include <chrono>
#include <vector>
using namespace std;
// x contains actual rows. At each time only the sampled pair is indexed.
extern "C" double line(const double*x,int N,int n,const int*I,int m,const double*plus,const double*minus,const double*U,double start,int method,double rate,double baseline,double*out) {
 auto begin=chrono::steady_clock::now();
 vector<double>A(m),B(m);
 double w=start;
 for(int j=0;j<m;j++){
   A[j]=plus[j]+(j?A[j-1]:0.);
   B[j]=minus[j]+(j?B[j-1]:0.);
 }
 A.back()=B.back()=1.;
 for(int t=0;t<N;t++){
   int l=0,h=m-1;double u=U[t*3];int latent=U[t*3+1]<w;
   auto cm=[&](int j){return method==1?(latent?A[j]:B[j]):w*A[j]+(1-w)*B[j];};
   while(l<h){int j=(l+h)/2;if(u<cm(j))h=j;else l=j+1;}
   double a=x[t*n+I[2*l]],b=x[t*n+I[2*l+1]];
   double r=(a-b)*(a-b);
   double p=w*plus[l]+(1-w)*minus[l];
   if(!(p>0))return -1;
   double post=method==1?latent:w*plus[l]/p;
   double eta=rate*w;
   if(method==1)r-=std::min(baseline,1-w);
   if(method==2)eta=rate;
   if(method==3){eta=rate*w*(1-w);r-=baseline;}
   out[t*5]=w;out[t*5+1]=.5*(a+b);out[t*5+2]=eta*w*(1-w);
   out[t*5+3]=r;out[t*5+4]=l;
   w=(1-eta*r)*w+(eta*r)*post;
   if(w< -1e-12||w>1+1e-12)return -1;
   w=max(0.,min(1.,w));
 }
 return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}

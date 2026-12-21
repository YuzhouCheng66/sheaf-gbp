#include <cmath>
#include <algorithm>
#include <chrono>
using namespace std;
// two designs D vs q, sampled via cumulative pair distributions
extern "C" double safe(const double*x,int N,const int*I,int m,const double*d,const double*q,const double*u,const double*risk0,const double*risk1,double*out){
 double cdf[2][128]={};
 if(m>128)return -1;
 for(int k=0;k<2;k++){
  for(int i=0;i<m;i++)cdf[k][i]=(k?q:d)[i]+(i?cdf[k][i-1]:0);
  cdf[k][m-1]=1.;
 }
 for(int j=0;j<4;j++){
  auto begin=chrono::steady_clock::now();
  double n[2]={},s[2]={},gain=0;int gate=-1;
  for(int t=1;t<=N;t++){
   int h=0;
   double b[2]={},lo[2]={},up[2]={};
   for(int k=0;k<2;k++){
    double v=n[k]>0?s[k]/n[k]:0;
    double r=n[k]>0?sqrt(log(4.*N/.05)/(2*n[k])):1;
    lo[k]=max(0.,v-r);up[k]=min(1.,v+r);b[k]=n[k]>0?v+sqrt(2*log(t)/n[k]):1.e60;
   }
   if(j==3){
    if(t<=N/5)h=t%2;
    else{
     if(gate<0)gate=lo[1]>up[0];h=gate;
    }
   }else{
    h=b[1]>b[0];
    if(h&&j>0){
     double a=j==1?.05:.20;
     double budget=a*t-(n[1]+1);
     if((n[1]+1)*lo[1]+budget*(budget<0?up[0]:lo[0])<0)h=0;
    }
   }
   int e=upper_bound(cdf[h],cdf[h]+m,u[3*(t-1)])-cdf[h];
   double z=x[12*(t-1)+I[2*e]]-x[12*(t-1)+I[2*e+1]];
   n[h]++;s[h]+=z*z;
   if(h)gain+=risk0[t-1]-risk1[t-1];
  }
  out[3*j]=gain;out[3*j+1]=n[1];out[3*j+2]=chrono::duration<double>(chrono::steady_clock::now()-begin).count();
 }
 return 1.;
}

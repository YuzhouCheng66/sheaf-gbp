#include <algorithm>
#include <cmath>
#include <chrono>
#include <vector>
using namespace std;
// Rules 0=static MOSS, 1=UCB1, 2=static smaller bonus, 3=greedy,
// 4=fixed explore then commit, 5=uncalibrated raw rewards, 6=halfway MOSS, 7=forced greedy.
extern "C" double play(const double*x,int N,int n,const int*I,int m,const double*Q,int K,
 const double*U,const int*order,int mode,int warm,int*arm,double*y) {
 auto begin=chrono::steady_clock::now();
 vector<int> cnt(K);vector<double> sums(K),ix(K,1e12),A(K*m);
 for(int k=0;k<K;k++) {
   double a=0;
   for(int j=0;j<m;j++){a+=Q[k*m+j];A[k*m+j]=min(1.,a);}
   if(abs(a-1)>1e-9)return -1.;
   A[(k+1)*m-1]=1.;
 }
 int winner=-1;
 for(int t=0;t<N;t++){
   int h=order[0];double best=-1e20;
   if(mode==4 && winner>=0)h=winner;
   else{
    for(int j=0;j<K;j++){
     int k=order[j];double score=ix[k];
     if(mode==1&&cnt[k])score=sums[k]/cnt[k]+sqrt(2*log(t+1)/cnt[k]);
     if(mode==4)score=t<warm*K?-cnt[k]:sums[k]/max(1,cnt[k]);
     if(mode==7&&cnt[k]<warm)score=1e12-cnt[k];
     if(score>best){best=score;h=k;}
    }
    if(mode==4 && t>=warm*K)winner=h;
   }
   int e=upper_bound(A.begin()+h*m,A.begin()+(h+1)*m,U[t*3])-A.begin()-h*m;
   if(e>=m||Q[h*m+e]<=0)return -2.;
   double a=x[t*n+I[2*e]],b=x[t*n+I[2*e+1]];
   double r=(a-b)*(a-b);
   arm[t]=h;y[t]=(a+b)*.5;
   sums[h]+=mode==5?r:(U[t*3+1]<r);
   double s=++cnt[h];
   double add=mode==2?.25:mode==6?.5:mode==3||mode==7?0:1;
   ix[h]=sums[h]/s+add*sqrt(max(0.,log(N/(K*s)))/s);
 }
 return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}
// Centered schedule. c is the precomputed null Bellman optimizer by remaining horizon.
extern "C" double bell(const double*x,int N,int n,const int*I,int m,const double*Q,
 const double*U,const double*c,double a,double*self,double*y,int mode){
 auto begin=chrono::steady_clock::now();
 vector<double>A(m),B(m);
 for(int j=0;j<m;j++){A[j]=Q[j]+(j?A[j-1]:0);B[j]=Q[m+j]+(j?B[j-1]:0);}
 A.back()=B.back()=1.;
 double w=a;
 for(int t=0;t<N;t++){
  bool h=U[t*3+1]<w;
  int l=0,k=m-1;
  while(l<k){int j=(l+k)/2;double cm=mode?(w*A[j]+(1-w)*B[j]):(h?A[j]:B[j]);if(U[t*3]<cm)k=j;else l=j+1;}
  double p=w*Q[l]+(1-w)*Q[m+l];
  if(p<=0)return -1;
  double u=x[t*n+I[2*l]],v=x[t*n+I[2*l+1]],r=(u-v)*(u-v);
  double pi=mode?w*Q[l]/p:h;
  double eta=min(c[N-t],min(w,1-w)/max(w,1-w));
  self[t*2]=w;self[t*2+1]=eta*w*(1-w);y[t]=(u+v)*.5;
  w+=eta*(r-.5)*(pi-w);
  if(w<0||w>1)return -2;
 }
 return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}

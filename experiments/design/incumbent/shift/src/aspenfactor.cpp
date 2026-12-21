#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
using namespace std;
// Standard Thompson sampling (independent beta priors). One binary observation per pull.
extern "C" double beta_draw(const double*x,int N,const int*I,int m,const double*Q,int K,
 const double*U,int seed,int*arm){
 auto start=chrono::steady_clock::now();mt19937_64 gen(seed);
 double A[16][128]={},s[16],f[16];
 if(K>16||m>128)return -1.;
 for(int i=0;i<K;i++){
  s[i]=f[i]=1.;
  for(int j=0;j<m;j++)A[i][j]=min(1.,(j?A[i][j-1]:0.)+Q[i*m+j]);
  A[i][m-1]=1.;
 }
 for(int t=0;t<N;t++){
  double best=-1;int h=-1;
  for(int i=0;i<K;i++){
   double z=gamma_distribution<double>(s[i])(gen);
   double r=z/(z+gamma_distribution<double>(f[i])(gen));
   if(r>best){best=r;h=i;}
  }
  arm[t]=h;
  int j=upper_bound(A[h],A[h]+m,U[t*3])-A[h];
  double z=x[t*12+I[2*j]]-x[t*12+I[2*j+1]];
  if(U[t*3+1]<z*z)s[h]++;else f[h]++;
 }
 return chrono::duration<double>(chrono::steady_clock::now()-start).count();
}

#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
using namespace std;
extern "C" double ts(const double*x,int N,const int*I,int m,const double*Q,
 const double*U,int seed,int*arm) {
 auto begin=chrono::steady_clock::now();mt19937_64 gen(seed);
 double A[2][128]={},s[2]={1,1},f[2]={1,1};
 for(int i=0;i<2;i++){
  for(int j=0;j<m;j++)A[i][j]=min(1.,(j?A[i][j-1]:0.)+Q[i*m+j]);
  A[i][m-1]=1.;
 }
 for(int t=0;t<N;t++){
  auto beta=[&](int i){double a=gamma_distribution<double>(s[i])(gen);return a/(a+gamma_distribution<double>(f[i])(gen));};
  double p=beta(0);int h=arm[t]=p<beta(1);
  int j=upper_bound(A[h],A[h]+m,U[t*3])-A[h];
  double z=x[t*12+I[2*j]]-x[t*12+I[2*j+1]];
  if(U[t*3+1]<z*z)s[h]++;else f[h]++;
 }
 return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}

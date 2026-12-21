#include <algorithm>
#include <cassert>
#include <cmath>
using namespace std;
// First two edge functions carry two coordinates each. The optional chord has one contrast.
template<int q,bool grouped>
void fit(int N,int d,const double* A,const double* Z,const double* X,double* R){
 for(int t=0;t<N;++t){
  double H[5][5]={},h[5][6]={},m[5][5]={},y[5][6]={},z[5][6]={};
  auto w=Z+12*t;
  for(int u=0;u<12;++u)for(int i=0;i<q;++i){
   double x=X[u*q+i];if(x==0)continue;
   for(int j=0;j<q;++j)H[i][j]+=(w[u]+1)*x*X[u*q+j];
   for(int k=0;k<d;++k)h[i][k]-=w[u]*x*A[u*d+k];
  }
  if constexpr(grouped){
   // Schur message to the remaining blocks, then reverse conditional means.
   for(int i=0;i<q;i+=2){
    int p=min(2,q-i);
    double inv[2][2]={{1./H[i][i],0},{0,0}};
    if(p==2){
     double b=H[i][i+1],s=H[i][i]*H[i+1][i+1]-b*b;assert(s>0);
     inv[0][0]=H[i+1][i+1]/s;inv[0][1]=inv[1][0]=-b/s;inv[1][1]=H[i][i]/s;
    }
    for(int l=0;l<p;++l)for(int r=0;r<p;++r){
     for(int j=i+p;j<q;++j)m[i+l][j]+=inv[l][r]*H[i+r][j];
     for(int k=0;k<d;++k)y[i+l][k]+=inv[l][r]*h[i+r][k];
    }
    for(int j=i+p;j<q;++j)for(int l=0;l<p;++l){
     for(int k=i+p;k<q;++k)H[j][k]-=H[j][i+l]*m[i+l][k];
     for(int k=0;k<d;++k)h[j][k]-=H[j][i+l]*y[i+l][k];
    }
   }
   for(int i=q-1;i>=0;--i)for(int k=0;k<d;++k){
    double a=y[i][k];
    for(int j=i+1;j<q;++j)a-=m[i][j]*z[j][k];
    z[i][k]=a;
   }
  } else {
   for(int i=0;i<q;++i){
    for(int j=0;j<=i;++j){
     double a=H[i][j];
     for(int r=0;r<j;++r)a-=m[i][r]*m[j][r];
     m[i][j]=i==j?sqrt(a):a/m[j][j];
    }
    for(int k=0;k<d;++k){
     double a=h[i][k];
     for(int j=0;j<i;++j)a-=m[i][j]*y[j][k];
     y[i][k]=a/m[i][i];
    }
   }
   for(int i=q-1;i>=0;--i)for(int k=0;k<d;++k){
    double a=y[i][k];
    for(int j=i+1;j<q;++j)a-=m[j][i]*z[j][k];
    z[i][k]=a/m[i][i];
   }
  }
  for(int u=0;u<12;++u)for(int k=0;k<d;++k){
   double a=A[u*d+k];
   for(int i=0;i<q;++i)a+=X[u*q+i]*z[i][k];
   R[(t*12+u)*d+k]=a;
  }
 }
}
extern "C" int solve(int N,int d,int q,int grouped,const double* A,const double* Z,const double* X,double* R){
 assert(d<=6 && (q==4||q==5));
 if(q==4){if(grouped)fit<4,true>(N,d,A,Z,X,R);else fit<4,false>(N,d,A,Z,X,R);}
 else {if(grouped)fit<5,true>(N,d,A,Z,X,R);else fit<5,false>(N,d,A,Z,X,R);}
 return 0;
}

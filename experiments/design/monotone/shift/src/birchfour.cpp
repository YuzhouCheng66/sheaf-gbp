#include <cmath>
#include <algorithm>
#include <chrono>
using namespace std;
namespace {
constexpr int n=12,m=48;
inline double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
inline bool project(const int* I,const double* p,int e,double* col){
 double G[n][n]={},h[n]={},z[n],D[n];
 for(int k=0;k<m;k++){
  int i=I[2*k],j=I[2*k+1];double w=p[k]*p[k];
  G[i][i]+=w;G[j][j]+=w;G[j][i]+=w;
 }
 h[I[2*e]]=h[I[2*e+1]]=p[e];
 // LDL^T solve with one right-hand side, lower triangular storage.
 for(int i=0;i<n;i++){
  if(!(G[i][i]>0))return false;
  D[i]=1/G[i][i];
  for(int j=n-1;j>i;j--){
   double a=G[j][i]*D[i];
   for(int k=i+1;k<=j;k++)G[j][k]-=a*G[k][i];
   G[j][i]=a;h[j]-=a*h[i];
  }
 }
 for(int i=n-1;i>=0;i--){
  z[i]=h[i]*D[i];
  for(int j=i+1;j<n;j++)z[i]-=G[j][i]*z[j];
 }
 for(int k=0;k<m;k++)col[k]=(k==e)-p[k]*(z[I[k*2]]+z[I[k*2+1]]);
 return true;
}
}
extern "C" int probe(const int*I,const double*p,int e,double*col){return project(I,p,e,col);}
static double maxz=0;
extern "C" double contraction(){return maxz;}
extern "C" double stepper(const double*x,int N,const int*I,const double*U,int mode,double scale,double*hist,int*edges){
 double start=now(),p[m],col[m],ys[n]={},cts[n]={},sum=0;
 maxz=0;fill(p,p+m,1./m);
 for(int t=0;t<N;t++){
  const double L=sqrt(12.),H=48/L;
  double eta=scale;
  if(mode==7)eta=min(1/(4*L),sqrt(H)/(16*sqrt(sqrt((t+1.)*N))));
  if(mode==8)eta=min(scale,12/sqrt(t+1.));
  double gamma=(mode==7?L*eta:0);
  if(mode>=9){
   eta=min(min(mode==10?.90:1.5,6/L),scale*sqrt(H)/sqrt(sqrt((t+1.)*N)));
   gamma=L*eta/128;
   if(mode==12)gamma=0;
   if(mode==13)eta=1.5;
  }
  auto a0=hist+t*m;
  for(int k=0;k<m;k++)a0[k]=(1-gamma)*p[k]+gamma/m;
  int e=0;double a=U[t*3]-a0[0];
  while(a>=0 && e<m-1)a-=a0[++e];
  edges[t]=e;int i=I[2*e],j=I[2*e+1];
  double u=x[n*t+i],v=x[n*t+j],r=(u-v)*(u-v),g=r;
  double mean=(sum+1)/(t+2.);
  if(mode==1)g-=.5;
  if(mode==2)g-=mean;
  if(mode==11)g=(U[3*t+1]<r);
  if(mode==6||mode==9||mode==11||mode==12||mode==13)g-=1./3;
  if(mode==3||mode==7||mode==8||mode==10)g-=((ys[i]+8*mean)/(cts[i]+8)+(ys[j]+8*mean)/(cts[j]+8))/2;
  if(mode==4)g=-2*(1-u)*(1-v);
  if(mode==5)g=-2*u*v;
  sum+=r;ys[i]+=r;ys[j]+=r;cts[i]++;cts[j]++;
  if(g==0.)continue;
  if(!project(I,p,e,col))return -1.;
  double delta=eta*g*p[e]/a0[e];
  for(int k=0;k<m;k++){double z=-delta*col[k];maxz=max(maxz,z);p[k]*=(1-z);}
 }
 return now()-start;
}

#include <algorithm>
#include <cmath>
#include <chrono>
using namespace std;
namespace {
constexpr int n=12,m=48;
struct Factor{
 double G[n][n]={},D[n];
 bool build(const int*I,const double*x){
  for(int k=0;k<m;k++){
   int i=I[2*k],j=I[2*k+1];double w=x[k]*x[k];
   G[i][i]+=w;G[j][j]+=w;G[j][i]+=w;
  }
  for(int i=0;i<n;i++){
   if(!(G[i][i]>0))return false;
   D[i]=1/G[i][i];
   for(int j=n-1;j>i;j--){
    double a=G[j][i]*D[i];
    for(int k=i+1;k<=j;k++)G[j][k]-=a*G[k][i];
    G[j][i]=a;
   }
  }
  return true;
 }
 void apply(const int*I,const double*x,double*vec,int e=-1)const{
  double h[n]={},z[n];
  if(e<0){
   for(int k=0;k<m;k++){
    double v=x[k]*vec[k];h[I[2*k]]+=v;h[I[2*k+1]]+=v;
   }
  }else h[I[2*e]]=h[I[2*e+1]]=x[e];
  for(int i=0;i<n;i++)for(int j=n-1;j>i;j--)h[j]-=G[j][i]*h[i];
  for(int i=n-1;i>=0;i--){
   z[i]=h[i]*D[i];
   for(int j=i+1;j<n;j++)z[i]-=G[j][i]*z[j];
  }
  for(int k=0;k<m;k++)vec[k]-=x[k]*(z[I[2*k]]+z[I[2*k+1]]);
 }
};
}
extern "C" double batched(const double*s,double lambda,const double*y,int T,const int*I,const double*U,int mode,double*hist,int*edges,double*logs){
 auto start=chrono::steady_clock::now();
 double x[m],sum[n]={},timeSum[n]={},seen[n]={},edgeSum[m]={},edgeCount[m]={},ems[n]={},rs=0;
 fill(x,x+m,1./m);
 for(int t=0;t<T;t++){
  const double L=sqrt(12.),H=48/L;
  double eta=min(1.5,8*sqrt(H)/sqrt(sqrt((t+1.)*T))),gamma=L*eta/128;
  double oldeta=eta;
  if(mode==1){eta=1.5;gamma=0;}
  if(mode==2){eta=.9;gamma=0;}
  if(mode==5)eta*=1.4;
  double* p=hist+t*m;
  for(int k=0;k<m;k++)p[k]=(1-gamma)*x[k]+gamma/m;
  int e=0;double a=U[3*t]-p[0];while(a>=0 && e<m-1)a-=p[++e];
  edges[t]=e;int i=I[2*e],j=I[2*e+1];
  double h=y[n*t+i]-y[n*t+j];
  double r=(h*h+2*lambda*(1-abs(s[n*t+i]-s[n*t+j])))/(1+2*lambda);
  double b=1./3;
  if(mode==2){double mean=(rs+1)/(t+2.);b=((ems[i]+8*mean)/(seen[i]+8)+(ems[j]+8*mean)/(seen[j]+8))/2;}
  Factor F;
  if(!F.build(I,x))return -1;
  if(mode==7)eta*=1.6;
  if(mode==10||mode==11)b=min(.5,(rs+1)/(t+2.));
  if(mode==8||mode==9||mode==10){
   double plus=0,minus=0;
   // One factorization, m right hand sides. Contiguous column index.
   alignas(64) double R[n][m]={},S[n][m],hi[m]={},lo[m]={};
   for(int f=0;f<m;f++)R[I[2*f]][f]=R[I[2*f+1]][f]=x[f];
   for(int u=0;u<n;u++)for(int v=n-1;v>u;v--)
    for(int f=0;f<m;f++)R[v][f]-=F.G[v][u]*R[u][f];
   for(int u=n-1;u>=0;u--){
    for(int f=0;f<m;f++)S[u][f]=R[u][f]*F.D[u];
    for(int v=u+1;v<n;v++)for(int f=0;f<m;f++)S[u][f]-=F.G[v][u]*S[v][f];
   }
   // x[f]/p[f] is positive and constant along a column. Delay scaling until after the reduction.
   for(int k=0;k<m;k++){
    int l=I[2*k],r=I[2*k+1];
    for(int f=0;f<m;f++){
     double v=(k==f)-x[k]*(S[l][f]+S[r][f]);
     hi[f]=max(hi[f],v);lo[f]=max(lo[f],-v);
    }
   }
   for(int f=0;f<m;f++){
    plus=max(plus,hi[f]*x[f]/p[f]);minus=max(minus,lo[f]*x[f]/p[f]);
   }
   if(mode==8)b=minus/(plus+minus);
   eta=min(4*eta,.80/max(b*plus,(1-b)*minus));
   if(eta<oldeta-1e-9)return -2;
  }
  double col[m]={};col[e]=1;
  F.apply(I,x,col,e);
  double u[m]={},alpha=0;
  if(mode==3||mode==4||mode==6){
   double w[n],v[n];for(int k=0;k<n;k++){w[k]=(1+sum[k])/(seen[k]+2);v[k]=(1+timeSum[k])/(seen[k]+2);}
   for(int k=0;k<m;k++){
    int l=I[2*k],d=I[2*k+1];
    double f=w[l]-w[d];
    double pred=(f*f+2*lambda*(1-abs(v[l]-v[d])))/(1+2*lambda);
    if(mode==4) pred=sin((t+1.)*(k+1)*1.789);
    if(mode==6) pred=(edgeSum[k]+2./3)/(edgeCount[k]+2);
    u[k]=x[k]*pred;
   }
   F.apply(I,x,u);
   double M=0;for(double z:u)M=max(M,abs(z));
   if(M>1.e-10){
    alpha=.2;
    for(int k=0;k<m;k++){u[k]/=M;if(u[k]!=0)alpha=min(alpha,2*eta*L*x[k]/abs(u[k]));}
   }
  }
  double risk=0;
  for(int k=0;k<m;k++){
   double c=col[k]+alpha*u[k]*u[e];
   double z=eta*(b-r)*x[e]/p[e]*c;
   risk=max(risk,z);
  }
  double delta=eta*(r-b)*x[e]/p[e];
  for(int k=0;k<m;k++)x[k]*=1+delta*(col[k]+alpha*u[k]*u[e]);
  for(int k:{i,j}){seen[k]++;sum[k]+=y[t*n+k];timeSum[k]+=s[t*n+k];ems[k]+=r;}
  rs+=r;edgeSum[e]+=r;edgeCount[e]++;
  logs[2*t]=eta/oldeta;logs[2*t+1]=risk;
 }
 return chrono::duration<double>(chrono::steady_clock::now()-start).count();
}

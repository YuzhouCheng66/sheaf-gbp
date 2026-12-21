// Decoder with linear work per observed path.  Heap root=1, leaves=[N,2N).
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cassert>
#include <chrono>
using namespace std;
struct Ridge{
 int m,N,d;
 const double *a;
 double alpha;
 vector<double> c,h,l,num,theta,p;
 Ridge(int m,int d,const double *a,const double *lambda,double alpha):
  m(m),N(1<<m),d(d),a(a),alpha(alpha),c(N),h(2*N),l(2*N*d),num(N*d),theta(N),p(d){
  for(int j=1;j<m;++j) for(int i=1<<j;i<(2<<j);i++){
   theta[i]=lambda[j-1]/lambda[m-1];c[i]=alpha/(theta[i]*theta[i]);
  }
 }
 // Access only the prefix ending at node i. Also record predictions along the path if requested.
 void predict(int i,int K,double *out,bool all=false){
  fill(p.begin(),p.end(),0.);
  for(int j=1;j<=K;j++){
   int u=i>>(K-j);
   for(int r=0;r<d;r++){
    int z=u*d+r;double q;
    if(u<N){
     double diff=(l[z]-num[z]-h[u]*p[r])/(c[u]+h[u]);
     p[r]+=diff;
     q=a[z]+diff/theta[u];
    }else q=a[z]-p[r];
    if(all||j==K)out[(all?j-1:0)*d+r]=q;
   }
  }
 }
 void observe(int i,double weight=1.){
  if(i>=N){
   h[i]+=weight;
   for(int r=0;r<d;r++)l[i*d+r]+=weight*a[i*d+r];
  }else{
   c[i]+=weight/(theta[i]*theta[i]);
   for(int r=0;r<d;r++)num[i*d+r]+=weight*a[i*d+r]/theta[i];
  }
  for(int u=i/2;u>1;u/=2){
   h[u]=0.;fill_n(l.begin()+u*d,d,0.);
   for(int v=2*u;v<=2*u+1;v++){
    if(v>=N){
     h[u]+=h[v];
     for(int r=0;r<d;r++)l[u*d+r]+=l[v*d+r];
    }else{
     double den=c[v]+h[v];
     h[u]+=c[v]*h[v]/den;
     for(int r=0;r<d;r++)l[u*d+r]+=(c[v]*l[v*d+r]+h[v]*num[v*d+r])/den;
    }
   }
  }
 }
};
// Operational path. k and i are exactly what the receiver knows.
extern "C" int run_tree(int m,int d,int n,const double *a,const double *lam,double alpha,const int *width,const int *node,double *pred){
 Ridge g(m,d,a,lam,alpha);
 for(int t=0;t<n;t++){
  assert(node[t]>=(1<<width[t]) && node[t]<(2<<width[t]));
  g.predict(node[t],width[t],pred+t*d);g.observe(node[t]);
 }
 return 0;
}
// Separate evaluation path, m=3, uniform width. Counterfactual path queries NEVER change state.
extern "C" int study(int d,int n,int reps,const double *a,const int *words,const int *width,
 const double *y,double *out,double *check){
 constexpr int M=10; // fixed, GBP(16), GBP(1), running, recent, exp pool, imitate, adapt-fast
 constexpr int D=8;
 assert(d>0 && d<=D);
 double lam[3]={1./3,1./3,1./3};
 double B[8]={};
 for(int i=2;i<8;i++){
  int j=i>=4?2:1;
  for(int k=j+1;k<=3;k++)for(int v=i<<(k-j);v<(i+1)<<(k-j);v++){
   double b=0.;
   for(int r=0;r<d;r++){double x=(a[v*d+r]-a[i*d+r])*(3-j)/(4.-j);b+=x*x;}
   B[i]=max(B[i],b);
  }
 }
 for(int rep=0;rep<reps;rep++){
  double *score=out+rep*M*9;
  Ridge g(3,d,a,lam,16.),small(3,d,a,lam,1.),ipw(3,d,a,lam,16.),complete(3,d,a,lam,16.);
  double u[8][4][D]={},cum[8][4]={},cnt[8]={},teacher[8][D]={},nlab[8]={};
  double q[M][3*D]={},f[8][4][D]={};
  for(int t=0;t<n;t++){
   int word=8+words[t],k=width[rep*n+t],seen=word>>(3-k);
   g.predict(word,3,q[1],true);small.predict(word,3,q[2],true);
   for(int j=1;j<=3;j++){
    int i=word>>(3-j);
    for(int r=0;r<d;r++){
     q[0][(j-1)*d+r]=a[i*d+r];
     for(int v=3;v<M;v++)q[v][(j-1)*d+r]=a[i*d+r];
     if(j<3)q[6][(j-1)*d+r]=(16.*a[i*d+r]+teacher[i][r])/(16.+nlab[i]);
    }
   }
   ipw.predict(word,3,q[8],true);complete.predict(word,3,q[9],true);
   for(int j=1;j<3;j++){
    int i=word>>(3-j);
    double den=0.,wt[4],lo=*min_element(cum[i],cum[i]+4);
    for(int v=0;v<4;v++){
     wt[v]=exp(-(cum[i][v]-lo)/max(8*B[i],1.e-30));den+=wt[v];
    }
    for(int r=0;r<d;r++){
     double mix=0.;
     for(int v=0;v<4;v++)mix+=wt[v]*u[i][v][r]/den;
     f[i][0][r]=u[i][1][r];f[i][1][r]=u[i][2][r];f[i][2][r]=mix;f[i][3][r]=u[i][3][r];
     for(int v=0;v<4;v++)for(int b=j;b<=3;b++){
      int m=v<3?v+3:7;
      q[m][(b-1)*d+r]+=(b==j?1.:-1./(3-j))*f[i][v][r];
     }
    }
   }
   // Only the scorer sees y and unrealized widths.
   for(int v=0;v<M;v++){
    auto s=score+9*v;
    for(int r=0;r<d;r++){
     double sum=0.;
     for(int j=1;j<=3;j++){
      int ix=(j-1)*d+r;
      double diff=q[v][ix]-y[t*d+r],de=q[v][ix]-q[0][ix];
      s[j-1]+=diff*diff;
      if(j==k)s[3]+=diff*diff;
      s[4]+=(q[v][ix]+q[0][ix])*de/3;
      sum+=de;
      s[5]+=de*de/3;
      if(j==k)s[6]+=de*(q[v][ix]+q[0][ix]);
     }
     s[7]=max(s[7],fabs(sum));
    }
   }
   if(rep==0)copy_n(q[1]+(k-1)*d,d,check+t*d);
   g.observe(seen);small.observe(seen);
   for(int j=1;j<=k;j++){ipw.observe(seen>>(k-j),1./(4-j));if(k==3)complete.observe(seen>>(3-j));}
   for(int j=1;j<k;j++){
    int i=seen>>(k-j);cnt[i]++;
    if(k==3)nlab[i]++;
    for(int r=0;r<d;r++){
     double target=(a[seen*d+r]-a[i*d+r])*(3-j)/(4.-j);
     for(int v=0;v<4;v++){double e=target-u[i][v][r];cum[i][v]+=e*e;}
     u[i][1][r]+=(target-u[i][1][r])/(cnt[i]+1.);
     u[i][2][r]+=(target-u[i][2][r])*.02;
     u[i][3][r]+=(target-u[i][3][r])*.2;
     if(k==3)teacher[i][r]+=a[seen*d+r];
    }
   }
  }
 }
 return 0;
}

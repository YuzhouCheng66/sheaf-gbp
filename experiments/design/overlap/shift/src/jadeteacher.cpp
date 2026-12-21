#include <cmath>
#include <cassert>
#include <algorithm>
#include <cstring>
using namespace std;
// Nonempty prefixes use heap IDs 2..15. Lookup is previous endpoint, current prefix, response.
constexpr int D=8,M=10;
struct Learner{
 int d;const double *table;double rate[2];
 double score[2][7]{}, cellscore[16][8][7]{};
 struct Cell{double v[3][D]{};int count=0;
 void update(const double *z,int d){
  ++count;
  for(int r=0;r<d;r++){
   v[0][r]+=(z[r]-v[0][r])/(count+1.);
   v[1][r]+=.02*(z[r]-v[1][r]);
   v[2][r]+=.2*(z[r]-v[2][r]);
  }
 }};
 Cell cells[16][8]{},imit[16][8]{};
 const double* a(int h,int v){return table+(h*16+v)*d;}
 double pred(int h,int v,int r){return a(h,v)[r]+(v<8?imit[h][v].v[2][r]:0.);}
 Learner(int d,const double*t,const double*cap):d(d),table(t){
  for(int j=0;j<2;j++)rate[j]=1./max(8.*cap[j],1.e-30);
 }
 void weights(double *out,double *s,int j){
  double lo=*min_element(s,s+7),den=0.;
  for(int i=0;i<7;i++){den+=out[i]=(i?1.:2.)*exp(-(s[i]-lo)*rate[j]);}
  for(int i=0;i<7;i++)out[i]/=den;
 }
 void read(int h,int i,int j,double f[M][D],bool all){
  auto&x=cells[h][i];auto&y=cells[0][i];double w[7],v[7];
  weights(w,score[j-1],j-1);
  if(all)weights(v,cellscore[h][i],j-1);
  for(int r=0;r<d;r++){
   double z=0.,u=0.;
   for(int l=1;l<7;l++){
    double b=(l<=3?x:y).v[(l-1)%3][r];z+=b*w[l];
    if(all)u+=b*v[l];
   }
   f[1][r]=z;
   if(all){
    f[2][r]=u;
    for(int l=0;l<3;l++){f[l+3][r]=x.v[l][r];f[l+6][r]=y.v[l][r];}
   }
  }
 }
 void update(int h,int v,int k,bool all){
  for(int j=1;j<k;j++){
   int i=v>>(k-j);
   auto&x=cells[h][i];auto&y=cells[0][i];
   double z[D],q[D];
   for(int r=0;r<d;r++){
    q[r]=a(h,v)[r]-a(h,i)[r];z[r]=(pred(h,v,r)-pred(h,i,r))*(3.-j)/(4.-j);
   }
   for(int l=0;l<7;l++){
    double loss=0.;
    for(int r=0;r<d;r++){
     double d0=z[r]-(l==0?0.:(l<=3?x:y).v[(l-1)%3][r]);loss+=d0*d0;
    }
    score[j-1][l]+=loss;
    if(all)cellscore[h][i][l]+=loss;
   }
   x.update(z,d);y.update(z,d);if(k==3)imit[h][i].update(q,d);
  }
 }
};
// Operational API never accepts untransmitted suffixes, scores or target labels.
extern "C" int online(int d,int n,const double *a,const double *cap,const int *w,const int *node,double *p){
 assert(d<=D);Learner g(d,a,cap);
 for(int t=1;t<n;t++){
  int h=node[t-1],v=node[t],k=w[t];
  double *b=p+t*d;for(int r=0;r<d;r++)b[r]=g.pred(h,v,r);
  for(int j=1;j<=k&&j<=2;j++){
   double f[M][D];g.read(h,v>>(k-j),j,f,false);
   for(int r=0;r<d;r++)b[r]+=(j==k?1.:-1./(3-j))*f[1][r];
  }
  g.update(h,v,k,false);
 }
 return 0;
}
// Scoring harness. Only received endpoints enter updates.
extern "C" int trial(int d,int n,const double *a,const double *cap,const int *w,const int *word,const double *Y,double *s,double *check){
 assert(d<=D);Learner g(d,a,cap);int h=(8+word[0])>>(3-w[0]);
 for(int t=1;t<n;t++){
  int W=8+word[t],K=w[t],seen=W>>(3-K);
  double f[M][D]{},b[M][D]{};g.read(h,W>>2,1,f,true);g.read(h,W>>1,2,b,true);
  for(int m=0;m<M;m++){
   for(int k=1;k<=3;k++){
    int v=W>>(3-k);
    for(int r=0;r<d;r++){
     double delta=k==1?f[m][r]:-.5*f[m][r]+(k==2?b[m][r]:-b[m][r]);
     if(m==9&&k<3)delta=-g.imit[h][v].v[2][r];
     double pred=g.pred(h,v,r)+delta,err=pred-Y[t*d+r];
     s[m*5+k-1]+=err*err;s[m*5+4]+=delta*(2*g.pred(h,v,r)+delta)/3;
     if(k==K){s[m*5+3]+=err*err;if(m==1)check[t*d+r]=pred;}
    }
   }
  }
  g.update(h,seen,K,true);h=seen;
 }
 return 0;
}

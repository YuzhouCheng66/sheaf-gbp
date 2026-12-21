#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <chrono>
#include <cstdlib>
using namespace std;
static const int NN=48,MM=1152;
struct Edge{int i,j;double D,mu;};
void trial(int n,int type,int seed,int mode,double delta,int T){
 Edge E[MM];int m=0;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
  if(type==0&&!(j==i+1||(i==0&&j==n-1)))continue;
  if(type==1&&i%2==j%2)continue;
  if(type==2&&i%3==j%3)continue;
  bool gold=(i%2==0&&j==i+1);
  double mu=.5+gold*delta;
  if(n==4){
   mu=gold?(i==0?1+min(delta,0.):max(0.,delta)):(1-delta)/2;
  }
  E[m++]={i,j,0.,mu};
 }
 double x[MM],p[MM],ys[NN]={},w[NN]={},pool=0,base=0,low=1,err=0,gain=0,reg=0;
 for(int k=0;k<m;k++){
  auto &r=E[k];
  bool other=((r.i==0&&r.j==n-1)||(r.j==r.i+1&&r.i%2));
  r.D=x[k]=type==2?.75/m+.25*other*2./n:1./m;
  base+=r.D*r.mu;
 }
 double best=n==4?.5+abs(delta)*.5:.5+delta;
 double L=min(sqrt(double(n)),3*log(2.*n)),H=(type==2?m/.75:m)/L;
 int rank=type==2?n:n-1;mt19937_64 rng(seed);
 auto start=chrono::steady_clock::now();
 for(int t=0;t<T;t++){
  double eta=mode==0?.90:mode==1?1.5:min(1/(4*L),sqrt(H)/(16*sqrt(sqrt((t+1.)*T))));
  double gamma=mode==2?L*eta:0, s=generate_canonical<double,53>(rng);
  double q=0,tot[NN]={},a=0;int e=m-1;
  for(int k=0;k<m;k++){
   auto r=E[k];q+=r.mu*(p[k]=(1-gamma)*x[k]+gamma*r.D);
   tot[r.i]+=p[k];tot[r.j]+=p[k];low=min(low,x[k]);
   a+=p[k];if(s<a&&e==m-1)e=k;
  }
  for(int i=0;i<n;i++)err=max(err,abs(tot[i]-2./n));
  reg+=(best-q)*.25;gain+=(q-base)*.25;
  auto r=E[e];double y=double(generate_canonical<double,53>(rng)<r.mu),b=(pool+1)/(t+2.);
  double c=mode==1?1./3:((ys[r.i]+8*b)/(w[r.i]+8)+(ys[r.j]+8*b)/(w[r.j]+8))/2;
  ys[r.i]+=y;ys[r.j]+=y;w[r.i]++;w[r.j]++;pool+=y;
  double G[NN][NN]={},h[NN]={},z[NN]={},D[NN];
  h[r.i]=h[r.j]=x[e];
  for(int k=0;k<m;k++){
   int i=E[k].i,j=E[k].j;double u=x[k]*x[k];
   G[i][i]+=u;G[j][j]+=u;G[j][i]+=u;
  }
  for(int i=0;i<rank;i++){
   if(!(G[i][i]>0))abort();
   D[i]=1/G[i][i];
   for(int j=rank-1;j>i;j--){
    double v=G[j][i]*D[i];
    for(int k=i+1;k<=j;k++)G[j][k]-=v*G[k][i];
    G[j][i]=v;h[j]-=v*h[i];
   }
  }
  for(int i=rank-1;i>=0;i--){
   z[i]=D[i]*h[i];
   for(int j=i+1;j<rank;j++)z[i]-=G[j][i]*z[j];
  }
  double mult=eta*x[e]/p[e]*(y-c);
  for(int k=0;k<m;k++){
   auto edge=E[k];x[k]*=1+mult*((k==e)-x[k]*(z[edge.i]+z[edge.j]));
   if(!(x[k]>0))abort();
  }
  if(!((t+1)&t)&&t>=3){
   double tm=chrono::duration<double>(chrono::steady_clock::now()-start).count();
   printf("%d,%d,%d,%d,%d,%d,%d,%.12g,%.14g,%.14g,%.14g,%.14g,%.14g,%.14g,%.14g,%.9g\n",n,m,type,seed,mode,T,t+1,delta,base,best,gain,reg,(q-base)*.25,err,low,tm);
  }
 }
}
int main(int argc,char**argv){
 int shard=atoi(argv[1]);
 puts("n,m,graph,seed,mode,T,t,delta,base,best,gain,regret,current,err,low,sec");
 for(int j=shard;j<40;j+=10)for(int type=0;type<3;type++)for(int n:{6,12,24,48})
  for(double d:{.05,.2})for(int mode=0;mode<3;mode++)
   trial(n,type,4600000+n*10000+type*1000+(d>.1?100:0)+j,mode,d,2048);
 for(int j=shard;j<2048;j+=10)for(int mode=0;mode<3;mode++)
  for(int a=-1;a<=1;a++)trial(4,0,6700000+(a+1)*10000+j,mode,a/256.,1024);
}

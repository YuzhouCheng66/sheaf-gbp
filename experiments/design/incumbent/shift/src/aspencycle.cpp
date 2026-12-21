#include <cstdio>
#include <cmath>
#include <random>
#include <algorithm>
#include <chrono>
using namespace std;
int main(int argc,char**argv){
 int j=atoi(argv[1]),T=(1<<(10+2*(j%6)))-1;
 double delta=(j<6?.25:4./sqrt(T));
 printf("T,delta,law,tape,method,gain,regret,first,lower,upper,sec\n");
 for(int tape=0;tape<48;tape++)for(int alg=0;alg<2;alg++){
  mt19937_64 rng(62000000+j*100+tape);
  auto rnd=[&](){return generate_canonical<double,53>(rng);};
  auto start=chrono::steady_clock::now();
  double l=0,h=1,sum=0;int first=-1;
  for(int L=alg?1:T;L<=T;L*=2){
   double q=max(l,min(h,.5));
   if(q!=.5&&first<0)first=L-1;
   int K=alg?4:2;
   int pi[4]={0,1,2,3},cnt[4]={};
   shuffle(pi,pi+K,rng);
   double s[4]={},ix[4]={1e12,1e12,1e12,1e12},z[4]={};
   for(int t=0;t<L;t++){
    int a=pi[0];for(int i=1;i<K;i++)if(ix[pi[i]]>ix[a])a=pi[i];
    double w=alg?(a==0?q:(2-q)/3):(a==0?1.:0.);
    sum+=w;
    int edge=2*(rnd()>=w)+(rnd()>.5);
    double p=(edge<2?w:1-w)/2;
    double r=rnd()<(.5+delta*(edge<2));
    z[edge]+=r/p;
    s[a]+=r;double n=++cnt[a];
    ix[a]=s[a]/n+sqrt(max(0.,log(double(L)/(K*n)))/n);
   }
   if(alg){
    for(double &v:z)v=min(1.,v/L);
    double d=(z[0]+z[1]-z[2]-z[3])/2;
    double eps=4*sqrt(2*4*log(8.*T*T/(double(L)*L))/(.5*L));
    if(d>0)l=max(l,h-2*eps/d);
    if(d<0)h=min(h,l-2*eps/d);
   }
  }
  printf("%d,%.12g,%d,%d,%s,%.12g,%.12g,%d,%.12g,%.12g,%.12g\n",T,delta,j/6,tape,alg?"adaptive":"full",(sum-.5*T)*delta/4,(T-sum)*delta/4,first,l,h,chrono::duration<double>(chrono::steady_clock::now()-start).count());
 }
}

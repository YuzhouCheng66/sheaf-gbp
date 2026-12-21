#include <random>
#include <cmath>
#include <cstdio>
#include <algorithm>
using namespace std;
int main(int argc,char**argv){
 int j=atoi(argv[1]),T=512<<(2*(j%3));double a=ldexp(.5,-2*(j/3));
 const int B=2048;
 printf("j,T,w,d,law,method,Ew,sd,excess,regret,negative,reps\n");
 for(int k=0;k<5;k++){
  double d=k==0?0:(k==1?.25:(k==2?-.25:(k==3?1:-1)*min(.25,.25/sqrt(a*T))));
  for(int m=0;m<5;m++){
   double E=0,V=0,F=0;
   mt19937_64 g(128000+j*50+k);
   auto u=[&](){return generate_canonical<double,53>(g);};
   double c=min(.5,sqrt((1/a-1)/T));
   for(int b=0;b<B;b++){
    double w=a,sum=0,N[2]={},R[2]={};
    for(int t=0;t<T;t++){
     if(m==2){
      auto ix=[&](int i){return R[i]/N[i]+sqrt(2*log(t+1)/N[i]);};
      w=t<2?t:(ix(1)>ix(0));
     }
     if(m==3)w=1;
     sum+=w;
     int h=u()<w;bool hit=u()<.5;double r=u()<(.5+(hit&&h?d:0));
     N[h]++;R[h]+=r;
     double eta=m==0?c*w:(m==1?.1:0);
     w+=eta*r*(h-w);
    }
    double y=sum/T;E+=y;V+=y*y;F+=d*(y-a)<0;
   }
   E/=B;
   printf("%d,%d,%.14g,%.14g,%d,%s,%.14g,%.14g,%.14g,%.14g,%.14g,%d\n",j,T,a,d,k, (const char*[]){"bound","constant","ucb","plain","D"}[m],E,sqrt(max(0.,V/B-E*E)),T*(a-E)*d/8,T*(1-E)*d/8,F/B,B);
  }
 }
}

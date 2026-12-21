#include <cmath>
#include <random>
#include <cstdio>
#include <algorithm>
using namespace std;
int main(int argc,char**argv){
 int sh=atoi(argv[1]);
 printf("T,law,delta,method,reps,sumA,sumA2,gain\n");
 const char*names[]={"edgeucb","edgequarter","edgets","pilot","moss","quarter"};
 for(int j=-4;j<=4;j++)for(int m=0;m<6;m++){
  double d=j?pow(4.,abs(j)-5):0;
  int sign=(j>0)-(j<0);
  double p[4]={1+(sign<0?-d:0.),sign>0?d:0.,(1-sign*d)/2,(1-sign*d)/2};
  double sum[5]={},sq[5]={};
  int reps=1024;
  for(int z=0;z<reps;z++){
   mt19937_64 g(1040000000LL+sh*10000000+(j+4)*100000+m*2000+z);
   auto u=[&](){return generate_canonical<double,53>(g);};
   double s[4]={},n[4]={},acnt=0;
   int at=0,target=4,winner=-1,priority=u()<.5;
   for(int t=0;t<1024;t++){
    int a=0;
    if(m<=2){
     double v[2]={};
     for(int i=0;i<4;i++){
      double index;
      if(m==2){
       double x=gamma_distribution<double>(s[i]+1)(g);
       index=x/(x+gamma_distribution<double>(1+n[i]-s[i])(g));
      }else index=n[i]?s[i]/n[i]+(m?.25:1.)*sqrt(2*log(t+1.)/n[i]):1.e5;
      v[i/2]+=index;
     }
     a=v[1]>v[0]?1:v[0]>v[1]?0:(u()<.5);
    }else if(m==3){
     if(t==256){
      double pooled=(s[0]+s[1]+s[2]+s[3])/256,v[2]={};
      for(int i=0;i<4;i++)v[i/2]+=(s[i]+8*pooled)/(n[i]+8);
      winner=v[1]>v[0]?1:v[0]>v[1]?0:(u()<.5);
     }
     a=t<256?(u()<.5):winner;
    }else{
     auto ix=[&](int k){
      double c=n[k]+n[k+1];
      return c?(s[k]+s[k+1])/c+(m==4?1.:.25)*sqrt(max(0.,log(512./c))/c):1.e5;
     };
     double x=ix(0),y=ix(2);
     a=y>x?1:x>y?0:priority;
    }
    int e=2*a+(u()<.5);n[e]++;s[e]+=(u()<p[e]);acnt+=m==3&&t<256?.5:1-a;
    if(t+1==target){
     sum[at]+=acnt;sq[at]+=acnt*acnt;
     at++;target*=4;
    }
   }
  }
  for(int k=0,t=4;k<5;k++,t*=4)
   printf("%d,%d,%.12g,%s,%d,%.1f,%.2f,%.16g\n",t,sign,d,names[m],reps,sum[k],sq[k],sign*d/4*(sum[k]/reps-t/2.));
 }
}

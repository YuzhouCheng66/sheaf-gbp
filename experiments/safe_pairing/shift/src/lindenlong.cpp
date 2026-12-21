#include <random>
#include <cmath>
#include <cassert>
#include <algorithm>
using namespace std;
static double dot(double*a,double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
extern "C" void testlong(int N, int seed, int b, const double* R, const double *means,double* out){
 for(int r=0;r<64;r++){
  mt19937 g(seed+r);uniform_real_distribution<double> U(0,1);
  uniform_int_distribution<int> J(0,N-1);
  double q[3]={1./3,1./3,1./3},cum=0,fin=0,pair[2]={},mn=1;
  for(int s=0;s+3*b<N;s+=3*b){
   double H[3][2][3]={},d[3]={};
   double m=min({q[0],q[1],q[2]});mn=min(mn,m);
   for(int h=0;h<3;h++){
    for(int l=0;l<b;l++){
     double u=U(g);int i=(u<q[0]?0:u<q[0]+q[1]?1:2),j=J(g),e=2*i+(U(g)<.5);
     for(int k=0;k<2;k++)H[h][k][i]+=(2*R[12*j+2*e+k]-1)/(3*q[i]*b);
    }
    for(int k=0;k<2;k++){
     auto a=H[h][k];double z=(a[0]+a[1]+a[2])/3;
     for(int i=0;i<3;i++)a[i]-=z;
    }
   }
   // Worst relative loss <= .5. The expectation of the step is delta times H(V).
   double delta=.375*pow(3*m,4),count=N-(s+3*b);
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)if(j!=i){
    int l=3-i-j;auto a=H[i][0],c=H[i][1],aa=H[j][0],cc=H[j][1],aaa=H[l][0],ccc=H[l][1];
    for(int k=0;k<3;k++)d[k]+=delta/6*(a[k]*(dot(cc,ccc)-dot(cc,aaa))+c[k]*(dot(aa,aaa)-dot(aa,ccc)));
   }
   for(int k=0;k<3;k++){
    q[k]+=d[k];assert(q[k]>0 && q[k]>=.5*m-1e-13);
    for(int l=0;l<2;l++)pair[l]+=count*d[k]*means[2*k+l]/N;
   }
   assert(abs(q[0]+q[1]+q[2]-1)<1.e-10);
   cum+=1.5*delta*count/N;fin+=1.5*delta;
  }
  *out++=cum;*out++=fin;*out++=mn;*out++=pair[0]/4;*out++=pair[1]/2;
 }
}

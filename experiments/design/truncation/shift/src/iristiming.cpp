#include <cassert>
#include <algorithm>
#include <cmath>
using namespace std;
// Compute best width-specific partition for each of 5145 output triples.
// Each triple alphabet has 8 states. Optional first- and second-level decisions stored as masks.
extern "C" int informed(const double* t,int h,double* out,int* code){
 for(int i=0;i<5145;i++,t+=64,out+=3,code+=3){
  double sums[256][8]={},z[256]={},best[256]={};int mask[256]={};
  for(int a=1;a<256;a++){
   int j=__builtin_ctz(a),b=a^(1<<j);double num=0;
   for(int l=0;l<=h;l++){sums[a][l]=sums[b][l]+t[8*j+l];if(l>0)num+=sums[a][l]*sums[a][l];}
   z[a]=sums[a][0]>0?num/sums[a][0]:0;
  }
  for(int a=1;a<255;a++){
   best[a]=z[a];mask[a]=a;
   for(int b=(a-1)&a;b>(a^b);b=(b-1)&a){
    double g=z[b]+z[a^b];if(g>best[a]){best[a]=g;mask[a]=b;}
   }
  }
  out[0]=out[1]=-1.;out[2]=0.;
  for(int a=1;a<=128;a*=2)out[2]+=z[a];
  for(int a=128;a<255;a++){
   int b=a^255;out[0]=max(out[0],z[a]+z[b]);
   if(best[a]+best[b]>out[1]){
    out[1]=best[a]+best[b];code[0]=a;code[1]=mask[a];code[2]=mask[b];
   }
  }
 }
 return 0;
}

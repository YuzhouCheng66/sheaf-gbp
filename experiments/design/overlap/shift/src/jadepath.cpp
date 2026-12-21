// Gaussian BP on a path of two-dimensional separators.
#include <vector>
#include <cassert>
struct Block {double L[4], z[2];};
extern "C" void chain(int n,const double* diag,const double* off,const double* h,double* z){
 std::vector<Block> buf(n);
 for(int i=0;i<n;i++){
  double a[4]={diag[2*i],0,0,diag[2*i+1]},b[2]={h[2*i],h[2*i+1]};
  if(i)for(int r=0;r<2;r++)for(int l=0;l<2;l++){
   double e=off[4*(i-1)+l*2+r];
   for(int q=0;q<2;q++)a[2*r+q]-=e*buf[i-1].L[l*2+q];
   b[r]-=e*buf[i-1].z[l];
  }
  double det=a[0]*a[3]-a[1]*a[2];assert(det>0);
  double C[4]={a[3]/det,-a[1]/det,-a[2]/det,a[0]/det};
  for(int r=0;r<2;r++){
   buf[i].z[r]=C[r*2]*b[0]+C[r*2+1]*b[1];
   if(i+1<n)for(int q=0;q<2;q++)buf[i].L[r*2+q]=C[r*2]*off[4*i+q]+C[r*2+1]*off[4*i+2+q];
  }
 }
 for(int i=n-1;i>=0;i--)for(int r=0;r<2;r++){
  z[2*i+r]=buf[i].z[r];
  if(i+1<n)for(int q=0;q<2;q++)z[2*i+r]-=buf[i].L[2*r+q]*z[2*i+2+q];
 }
}

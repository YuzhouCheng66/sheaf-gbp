// Reusable planning kernels. Scalar diagonals plus one or two shared coordinates per facet.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
using std::vector;
extern "C" int direct(int p,int n,int h,int k,const int *c,const int *t,const double *cov,int *out,double *steps){
 vector<double> a(cov,cov+p*p); vector<char> used(n);
 for(int j=0;j<k;j++){
  int best=-1;double gain=-1;
  for(int l=0;l<n;l++)if(!used[l]){
   int i=c[l]; const auto *x=&a[i*p];double s=0;
   for(int r=0;r<h;r++)s+=x[t[r]]*x[t[r]];
   if(!(x[i]>0))return 1;
   s/=x[i];if(s>gain){gain=s;best=l;}
  }
  if(best<0)return 2;
  int i=c[best];out[j]=i;steps[j]=gain;used[best]=1;
  // A symmetric Schur step, only rows of still eligible queries matter.
  const double *x=&a[p*i];double iv=1./x[i];
  for(int l=0;l<n;l++)if(!used[l]){
   double *b=&a[p*c[l]];double w=b[i]*iv;
   for(int r=0;r<p;r++)b[r]-=w*x[r];
  }
 }
 return 0;
}
extern "C" int reduced(int G,int m,int r,int k,const int *c,const int *t,const double *a,const double *d,const double *B,const double *M,int *out,double *steps){
 int n=G*m/2,R=G*r;
 if(r<1||r>2||k>n)return 9;
 vector<double> H(M,M+R*R),J(R*R),u(R),den(G,1),energy(G),ba(R),gram(R*r),X(R*R);
 vector<double> y(R),f(R);vector<char> used(n);
 for(int l=0;l<n;l++){
  int i=t[l],g=i/m;energy[g]+=a[i]*a[i];
  for(int j=0;j<r;j++){
   ba[g*r+j]+=a[i]*B[i*r+j];
   for(int z=0;z<r;z++)gram[(g*r+j)*r+z]+=B[i*r+j]*B[i*r+z];
  }
 }
 for(int i=0;i<R;i++)for(int j=0;j<r;j++){
  double val=gram[i*r+j];int l=i-i%r+j;
  for(int z=0;z<R;z++)X[i*R+z]+=val*H[l*R+z];
 }
 for(int i=0;i<R;i++)for(int l=0;l<R;l++){
  double w=H[i*R+l];
  for(int z=0;z<R;z++)J[i*R+z]+=w*X[l*R+z];
 }
 for(int h=0;h<k;h++){
  int best=-1;double gain=-1,lam=0,bb[2]={},ww[2]={};
  for(int q=0;q<n;q++)if(!used[q]){
   int i=c[q],g=i/m,j=g*r;double w[2],b[2],s=a[i]/den[g];
   double num=s*s*energy[g],var=d[i]+s*a[i];
   for(int z=0;z<r;z++){w[z]=B[i*r+z]-a[i]*u[j+z];b[z]=s*(ba[j+z]-energy[g]*u[j+z]);}
   for(int z=0;z<r;z++)for(int l=0;l<r;l++){
    int off=(j+z)*R+j+l;var+=w[z]*H[off]*w[l];
    num+=(2*b[z]*H[off]+w[z]*J[off])*w[l];
   }
   if(!(var>0))return 1;
   double inc=num/var;
   if(inc>gain){best=q;gain=inc;lam=var;for(int z=0;z<r;z++){bb[z]=b[z];ww[z]=w[z];}}
  }
  if(best<0)return 2;
  int i=c[best],g=i/m,j=g*r;used[best]=1;out[h]=i;steps[h]=gain;
  den[g]+=a[i]*a[i]/d[i];
  for(int z=0;z<r;z++)u[j+z]+=a[i]*ww[z]/(d[i]*den[g]);
  for(int z=0;z<R;z++){
   double yy=0,ff=0;
   for(int l=0;l<r;l++){int id=z*R+j+l;yy+=H[id]*ww[l];ff+=H[id]*bb[l]+J[id]*ww[l];}
   y[z]=yy;f[z]=ff;
  }
  for(int z=0;z<R;z++){
   double p=y[z]/lam,q=(f[z]-gain*y[z])/lam;
   for(int l=0;l<R;l++){int id=z*R+l;H[id]-=p*y[l];J[id]-=p*f[l]+q*y[l];}
  }
 }
 return 0;
}

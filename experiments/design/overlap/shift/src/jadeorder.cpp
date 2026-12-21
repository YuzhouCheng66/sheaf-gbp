#include "jadecore.cpp"
// Here history is sampled independently to permit reordering whole transitions.
extern "C" int transitions(int d,int n,const double *a,const double *cap,const int *w,const int *h,const int *node,const int *word,const double *Y,double *s){
 Learner g(d,a,cap);
 for(int t=0;t<n;t++){
  int W=8+word[t],K=w[t],p=h[t];
  double f[M][D]{},b[M][D]{};g.read(p,W>>2,1,f,false);g.read(p,W>>1,2,b,false);
  for(int k=1;k<=3;k++){
   int v=W>>(3-k);
   for(int r=0;r<d;r++){
    double delta=k==1?f[1][r]:-.5*f[1][r]+(k==2?b[1][r]:-b[1][r]);
    double B=g.a(p,v)[r],x=B-Y[t*d+r];
    s[0]+=x*x/3;s[1]+=(-delta*(2*x+delta))/3;s[2]+=(-delta*(2*B+delta))/3;
    if(k==K)s[3]+=(-delta*(2*x+delta));
   }
  }
  g.update(p,node[t],K,false);
 }
 return 0;
}
extern "C" int fixed(int d,int n,const double *a,const double *cap,const int *w,const int *node,double *p){
 for(int t=1;t<n;t++)copy_n(a+(node[t-1]*16+node[t])*d,d,p+t*d);
 return 0;
}
extern "C" int quick(int d,int n,const double *a,const double *cap,const int *w,const int *node,double *p){
 double u[16][8][8]={};
 for(int t=1;t<n;t++){
  int j=node[t-1],v=node[t];
  const double* b=a+(j*16+v)*d;
  for(int r=0;r<d;r++)p[t*d+r]=b[r]+(v<8?u[j][v][r]:0.);
  if(v>=8)for(int k=1;k<3;k++){
   int i=v>>(3-k);
   for(int r=0;r<d;r++){
    double &x=u[j][i][r];
    x+=.2*(b[r]-a[(j*16+i)*d+r]-x);
   }
  }
 }
 return 0;
}
extern "C" int memory(){return sizeof(Learner);}

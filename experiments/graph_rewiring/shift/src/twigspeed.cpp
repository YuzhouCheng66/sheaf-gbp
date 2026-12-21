// FP64. Batch of 32 frames, preplanned graph and calibration. No graph-dependent global state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
constexpr int B=32;
struct V { double x[B]; };
static inline void axpy(V& y,const V& x,double a) {
  for(int j=0;j<B;++j)y.x[j]+=a*x.x[j];
}
static inline void bias(V& y,double b){std::fill(y.x,y.x+B,b);}
extern "C" double clocked(int reps,int n,int m,int count,const int* header,const int* idx,const double* val,
              const V* input,V* output,V* work) {
 auto t=std::chrono::steady_clock::now();
 for(int it=0;it<reps;++it){
  const double* f=val;const int* p=idx;
  for(int j=0;j<m;++j)bias(output[j],f[j]); f+=m;
  for(int b=0;b<count;++b) {
   int mode=header[4*b],edges=header[4*b+1],steps=header[4*b+2],extra=header[4*b+3];
   if(mode==3){
    for(int i=0;i<m;++i)for(int k=0;k<extra;++k)axpy(output[i],input[*p++],*f++);
    continue;
   }
   const int *src=p,*dest=p+m,*u=p+2*m,*v=u+edges;
   p=v+edges;
   V *field=work,*msg=field+n,*aux=msg+edges;
   std::fill(field,field+n,V{});
   for(int j=0;j<m;++j)field[src[j]]=input[j];
   if(mode==0){
    // Up and down canonical Gaussian elimination.
    const double *gain=f,*inv=gain+n; f+=2*n;
    for(int k=edges-1;k>=0;--k)axpy(field[v[k]],field[u[k]],gain[u[k]]);
    for(double& x:field[0].x)x*=inv[0];
    for(int k=0;k<edges;++k)for(int j=0;j<B;++j)
      field[u[k]].x[j]=field[u[k]].x[j]*inv[u[k]]+field[v[k]].x[j]*gain[u[k]];
    for(int j=0;j<m;++j)axpy(output[j],field[dest[j]],*f++);
    for(int k=0;k<extra;++k) {
     for(int j=0;j<B;++j)msg[k].x[j]=field[p[k]].x[j]-field[p[k+extra]].x[j];
    }
    p+=2*extra;
    for(int j=0;j<m;++j)for(int k=0;k<extra;++k)axpy(output[j],msg[k],*f++);
   } else if(mode==1){
    // Synchronous cavity means. Forward and reverse arcs are consecutive halves.
    std::fill(msg,msg+edges,V{});
    int half=edges/2;
    for(int s=0;s<steps;++s){
     for(int k=0;k<half;++k){
      const int l=k+half;double a=f[k],c=f[l];
      for(int j=0;j<B;++j){
        double old=msg[k].x[j];
        msg[k].x[j]=a*(field[u[k]].x[j]-msg[l].x[j]);
        msg[l].x[j]=c*(field[u[l]].x[j]-old);
      }
     }
     f+=edges;
     std::fill(field,field+n,V{});
     for(int j=0;j<m;++j)field[src[j]]=input[j];
     for(int k=0;k<edges;++k)axpy(field[v[k]],msg[k],1.);
    }
    for(int j=0;j<m;++j)axpy(output[j],field[dest[j]],*f++);
   } else if(mode==2){
    const double *deg=f;f+=n;
    for(int s=0;s<steps;++s){
     std::fill(aux,aux+n,V{});
     for(int k=0;k<edges;++k)axpy(aux[v[k]],field[u[k]],deg[v[k]]);
     std::swap(aux,field);
     for(int j=0;j<m;++j)axpy(output[j],field[dest[j]],*f++);
    }
   }
  }
 }
 return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/(B*reps);
}

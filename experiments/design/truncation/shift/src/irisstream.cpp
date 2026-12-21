#include "iristree.cpp"
// Entire algorithm loop uses only received nodes, widths and the frozen tables.
// Causal scoring below done in a separate call. d<=8, m=3.
extern "C" int replay(int id,int d,int n,const double *a,const int *width,const int *node,double *out){
 const int win=(id==4?128:32);
 const bool in_tree=id>=1&&id<=4;
 double u[8][4][8]={},B[8]={},cum[8][4]={},cnt[8]={},lam[3]={1./3,1./3,1./3};
 assert(d<=8);
 Ridge g(3,d,a,lam,id==1?16.:1.);
 if(id==6)for(int i=2;i<8;i++){
  int j=i>=4?2:1;
  for(int k=j+1;k<=3;k++)for(int v=i<<(k-j);v<((i+1)<<(k-j));v++){
   double b=0.;
   for(int r=0;r<d;r++){double x=(a[v*d+r]-a[i*d+r])*(3-j)/(4.-j);b+=x*x;}
   B[i]=max(B[i],b);
  }
 }
 auto obs=[&](int t,int w){
  int i=node[t],k=width[t];
  if(id==1||id==2)g.observe(i,w);
  else if(k==3)for(int j=1;j<=3;j++)g.observe(i>>(3-j),w);
 };
 for(int t=0;t<n;t++){
  int v=node[t],k=width[t];
  double *p=out+t*d;
  if(in_tree){
   g.predict(v,k,p);obs(t,1);if(id!=1&&t>=win)obs(t-win,-1);continue;
  }
  copy_n(a+v*d,d,p);
  if(id==0)continue;
  if(id>=7){
   if(k<3)for(int r=0;r<d;r++)p[r]+=u[v][0][r];
   if(k==3)for(int j=1;j<=2;j++){
    int i=v>>(3-j);cnt[i]++;
    for(int r=0;r<d;r++)u[i][0][r]+=(a[v*d+r]-a[i*d+r]-u[i][0][r])*(id==7?1./(16.+cnt[i]):.2);
   }
   continue;
  }
  for(int j=1;j<=2&&j<=k;j++){
   int i=v>>(k-j);
   double wt[4]={},den=0.;
   if(id==6){
    double low=*min_element(cum[i],cum[i]+4);
    for(int h=0;h<4;h++){
     wt[h]=exp(-(cum[i][h]-low)/max(8*B[i],1.e-30));den+=wt[h];
    }
   }
   for(int r=0;r<d;r++){
    double f=u[i][3][r];
    if(id==6){f=0.;for(int h=0;h<4;h++)f+=wt[h]*u[i][h][r]/den;}
    p[r]+=(k==j?1.:-1./(3-j))*f;
   }
   if(k>j){
    cnt[i]++;
    for(int r=0;r<d;r++){
     double z=(a[v*d+r]-a[i*d+r])*(3.-j)/(4.-j);
     if(id==6){
      for(int h=0;h<4;h++){double e=u[i][h][r]-z;cum[i][h]+=e*e;}
      u[i][1][r]+=(z-u[i][1][r])/(cnt[i]+1.);
      u[i][2][r]+=(z-u[i][2][r])*.02;
     }
     u[i][3][r]+=(z-u[i][3][r])*.2;
    }
   }
  }
 }
 return 0;
}

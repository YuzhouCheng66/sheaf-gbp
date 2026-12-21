#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <cassert>
using namespace std;
using Word=array<int,8>;
struct Child {int l,r;double now,next;};
extern "C" int design(int n,const double *table,double *D,int *id,double *sol,int pass,int start){
 vector<int> s[256];double best[256];int cut[256];
 for(int a=1;a<256;++a){
   for(int p=(a-1)&a;p;p=(p-1)&a)if(p>(a^p))s[a].push_back(p);
   if(s[a].empty())s[a].push_back(a);
 }
 {
  double top[3]={-1,-1,-1};
  if(pass&1)for(int j=0;j<3;j++){
   const double *g=sol+3*j;
   assert(min({D[0],D[1],D[2]})>0);
   if(id[9*j]>=0)top[j]=j==1?g[0]+g[1]+g[2]:min({g[0]/D[0],g[1]/D[1],g[2]/D[2]});
  }
  double E[256]={};double sums[256][8];
  for(int i=0;i<n;i++){
   const double *rows=table+i*64;
   auto val=[&](int a){
    double *p=sums[a],z=0;
    if(pass<2){for(int d=1;d<=6;d++)z+=p[d]*p[d];}
    else z=p[7]*p[7];
    E[a]=p[0]>0?z/p[0]:0;
   };
   double f=0;
   for(int h=0;h<8;h++){
    int a=1<<h;
    copy_n(rows+h*8,8,sums[a]);val(a);f+=E[a];
   }
   bool opt=pass&1;
   if(opt){
    if(f/D[2]<top[0]-1.e-11 && f+min(f,D[1])+min(f,D[0])<top[1]-1.e-11 && f<D[2]-1.e-11)continue;
   }else{
    D[2]=max(D[2],f);
    if(f<=D[0])continue;
   }
   for(int a=2;a<256;a*=2)for(int t=1;t<a&&a+t<255;t++){
    for(int d=0;d<8;d++)sums[a+t][d]=sums[a][d]+sums[t][d];
    val(a+t);
   }
   if(!opt){
    for(int a:s[255])D[0]=max(D[0],E[a]+E[255^a]);
    if(f<=D[1])continue;
   }
   best[0]=0;cut[0]=0;
   for(int a=1;a<255;++a){
    best[a]=-1;
    for(int u:s[a]){double z=E[u]+E[a^u];if(z>best[a]){best[a]=z;cut[a]=u;}}
   }
   if(!opt){
    for(int a:s[255]){D[0]=max(D[0],E[a]+E[255^a]);D[1]=max(D[1],best[a]+best[255^a]);}
    continue;
   }
   auto score=[&](double x,double y,double z){return min({x/D[0],y/D[1],z/D[2]});};
   vector<Child> u,v;
   auto build=[&](int a,vector<Child>& dest){
    dest.clear();
    for(int b:s[a]){
     int c=a^b;Child r={b,c,E[b]+E[c],best[b]+best[c]};
     bool skip=false;
     for(auto &y:dest)if(y.now>=r.now && y.next>=r.next){skip=true;break;}
     if(skip)continue;
     dest.erase(remove_if(dest.begin(),dest.end(),[&](Child x){return x.now<=r.now&&x.next<=r.next;}),dest.end());
     dest.push_back(r);
    }
   };
   for(int a:s[255]){
    int b=255^a;double x=E[a]+E[b],ymax=best[a]+best[b],wmax=score(x,ymax,f);
    if(wmax<top[0]-1e-11 && x+ymax+f<top[1]-1e-11 && (f<D[2]-1e-11||wmax<top[2]-1e-11))continue;
    build(a,u);build(b,v);
    for(auto l:u)for(auto r:v){
     double y=l.now+r.now,z=l.next+r.next,w=score(x,y,z);
     double val[3]={w,x+y+z,z>=D[2]-1.e-12?w:-2};
     for(int k=0;k<3;k++)if(val[k]>top[k]){
      top[k]=val[k];int *h=id+9*k;h[0]=i+start;
      int cell[]={l.l,l.r,r.l,r.r};
      for(int c=0;c<4;c++)for(int j=0;j<8;j++)if(cell[c]>>j&1)h[1+j]=2*c+((cut[cell[c]]>>j)&1);
      sol[3*k]=x;sol[3*k+1]=y;sol[3*k+2]=z;
     }
    }
   }
  }

 }
 return 0;
}

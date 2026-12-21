#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <cassert>
using namespace std;
using Word=array<int,8>;
struct Child {int l,r;double now,next;};
extern "C" int design(int n,const double *table,double *D,int *id,double *sol,int audit){
 vector<int> s[256];double best[256];int cut[256];
 for(int a=1;a<256;++a){
   for(int p=(a-1)&a;p;p=(p-1)&a)if(p>(a^p))s[a].push_back(p);
   if(s[a].empty())s[a].push_back(a);
 }
 if(audit!=2)for(int k=0;k<3;k++)D[k]=0;
 for(int pass=audit==2?1:0;pass<(audit==1?1:2);++pass){
  double top[3]={-1,-1,-1};
  for(int i=0;i<n;i++){
   const double *E=table+i*256;
   double f=0;for(int h=1;h<256;h*=2)f+=E[h];
   if(pass==0)D[2]=max(D[2],f);
   best[0]=0;cut[0]=0;
   for(int a=1;a<255;++a){
    best[a]=-1;
    for(int u:s[a]){double z=E[u]+E[a^u];if(z>best[a]){best[a]=z;cut[a]=u;}}
   }
   if(!pass){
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
      top[k]=val[k];int *h=id+9*k;h[0]=i;
      int cell[]={l.l,l.r,r.l,r.r};
      for(int c=0;c<4;c++)for(int j=0;j<8;j++)if(cell[c]>>j&1)h[1+j]=2*c+((cut[cell[c]]>>j)&1);
      sol[3*k]=x;sol[3*k+1]=y;sol[3*k+2]=z;
     }
    }
   }
  }
  if(pass&&*min_element(top,top+(audit==2?2:3))<0)return 1;
 }
 return 0;
}

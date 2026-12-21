// Independent decision checker. Search interval tails on a dyadic mesh.
// No incumbent values, heuristic estimates, optimizer, or earlier node counts as inputs.
#include <iostream>
#include <vector>
#include <algorithm>
#include <array>
#include <cassert>
#ifdef NDEBUG
#error Use assertion-enabled builds
#endif
using namespace std;
using Z=long long;
using Point=array<Z,4>;
const Z scale=10000000, unit=1LL<<23;
struct Certificate {
 vector<Point> profiles;
 Point U;
 Z count=0,threshold;
 void prove(Point low,Point high){
   count++;
   for(int i=2;i>=0;--i) low[i]=max(low[i],low[i+1]);
   for(int i=1;i<4;++i) high[i]=min(high[i],high[i-1]);
   for(int i=0;i<4;i++) if(low[i]>high[i])return;
   Z s=0;
   int j=0;
   for(int i=0;i<4;i++){
     Z y=i==3?0:low[i+1],x=high[i];
     Z a=(U[i]*(x-y)+unit-1)/unit;
     Z b=x?((x-y)*scale+x-1)/x:0;
     s+=min(a,b);
     if(high[i]-low[i]>high[j]-low[j]) j=i;
   }
   if(s*threshold<=scale*10000)return;
   for(auto &m:profiles){
     Z p=0;
     for(int i=0;i<4;i++)p+=m[i]*(low[i]-(i==3?0:low[i+1]));
     if(p>scale*unit)return;
   }
   assert(high[j]>low[j]+1);
   Z mid=(low[j]+high[j])/2;
   Point h=high,l=low;h[j]=mid;l[j]=mid;
   prove(low,h);prove(l,high);
 }
};
int main(int argc,char**argv){
 if(argc!=2)return 1;
 Z target=stoll(argv[1]);assert(target>=1000 && target<=10000);
 int id,n;
 cout<<"idx,n,checked,boxes\n";
 while(cin>>id){
   Certificate c;c.threshold=target;
   for(auto &u:c.U)if(!(cin>>u)||u<=0||u>4*scale)return 2;
   if(!(cin>>n)||n<=0||n>705)return 3;
   Point v;
   Z floor=0;
   for(int j=0;j<n;j++){
     for(int i=0;i<4;i++){
       if(!(cin>>v[i])||v[i]>(c.U)[i]||v[i]<(i?v[i-1]:0))return 4;
     }
     floor=max(floor,v[0]);
     c.profiles.push_back(v);
   }
   assert(floor>=scale/2);
   Point top;top.fill(2*unit);
   c.prove({},top);
   cout<<id<<','<<n<<','<<target<<','<<c.count<<'\n';cout.flush();
 }
}

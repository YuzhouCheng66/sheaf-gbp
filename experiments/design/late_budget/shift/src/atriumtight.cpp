// Integer upper bound on max sum_i (P_i - P_{i+1}) min(U_i,1/P_i).
// Input: t, U[4], number of witnesses, rows of 4 certified lower gains. Units 1e-7.
#include <array>
#include <algorithm>
#include <string>
#include <iostream>
#include <vector>
#include <cassert>
#ifdef NDEBUG
#error Assertions required
#endif
#include <cstdint>
using namespace std;
using I=int64_t;
using V=array<I,4>;
constexpr I G=10000000,S=1000000,H=10000000,TOL=12000;
struct Check{
 vector<V> w;
 V u,best{};
 I boxes=0,inc=0;
 I term(I x,I y,int i,bool upper){
   if(x<=y)return 0;
   if(x*u[i] <= S*G){
     // H=G
     return ((x-y)*u[i]+(upper?S-1:0))/S;
   }
   return ((x-y)*H+(upper?x-1:0))/x;
 }
 bool point(V p){
   for(auto &v:w){
     I c=0;
     for(int i=0;i<4;i++)c+=v[i]*p[i];
     if(c>G*S)return false;
   }
   I low=0;
   for(int i=0;i<4;i++)low+=term(p[i],i==3?0:p[i+1],i,false);
   if(low>inc){inc=low;best=p;}
   return true;
 }
 I search(V l,V h){
   ++boxes;
   for(int i=2;i>=0;i--)l[i]=max(l[i],l[i+1]);
   for(auto &v:w){
     I rem=G*S;
     for(int i=0;i<4;i++)rem-=v[i]*l[i];
     if(rem<0)return 0;
     for(int i=0;i<4;i++) if(v[i])h[i]=min(h[i],l[i]+(rem+v[i]-1)/v[i]);
   }
   for(int i=1;i<4;i++)h[i]=min(h[i-1],h[i]);
   I ub=0,ub2=0,big=0,prev=0;int j=-1;
   for(int i=0;i<4;i++){
      if(l[i]>h[i])return 0;
      ub+=term(h[i],i==3?0:l[i+1],i,true);
      // replace min(U_i,1/P_i) by its rounded-up value at l_i.
      // Increasing slopes then allow replacing each P_i by h_i.
      I d=l[i]==0?u[i]:min(u[i],(S*G+l[i]-1)/l[i]);
      assert(d>=prev);
      ub2+=(d-prev)*h[i];prev=d;
      I gap=h[i]-l[i];
      if(gap>1 && gap*d>big){big=gap*d;j=i;}
   }
   ub=min(ub,(ub2+S-1)/S);
   if(ub<=inc+TOL||j<0||boxes>24000000)return ub;
   V mid;
   for(int i=0;i<4;i++)mid[i]=(h[i]+l[i])/2;
   point(mid);
   if(ub<=inc+TOL)return ub;
   V lower=h,upper=l;
   lower[j]=upper[j]=mid[j];
   I a=search(l,lower);I b=search(upper,h);
   return min(ub,max(a,b));
 }
 void solve(string tag){
   V h{0,0,0,0},l{};
   for(auto v:w){
    I x=0;
    for(int i=0;i<4;i++){x+=v[i];h[i]=max(h[i],x);}
   }

   for(int i=0;i<4;i++){assert(h[i]>G/16 && h[i]<=u[i]);h[i]=(S*G+h[i]-1)/h[i];assert(h[i]<=16*S);}
   // initialize using feasible price vectors along a coarse lattice of rays
   for(I i=0;i<=12;i++)for(I j=0;j<=i;j++)for(I k=0;k<=j;k++){
     V p{12,i,j,k};I cap=0;
     for(auto v:w){
       I cost=0;for(int r=0;r<4;r++)cost+=v[r]*p[r];cap=max(cap,cost);
     }
     for(auto &x:p)x=x*G*S/cap;
     point(p);
     for(int g=0;g<4;g++)if(p[g]*u[g]>S*G){
        V t;for(int r=0;r<4;r++)t[r]=(__int128)p[r]*G*S/(p[g]*u[g]);
        point(t);
     }
   }
   // Ceil every real-valued feasible upper endpoint to keep all continuous prices.
   I ub=search(l,h);
   assert(ub>=inc && inc>0 && ub<=4*H);
   cout<<tag<<','<<inc<<','<<ub<<','<<H*H/ub<<','<<boxes;
   for(auto p:best)cout<<','<<p;cout<<'\n';
 }
};
int main(){
 string t;
 cout<<"t,costlo,costhi,lower,nodes,p0,p1,p2,p3\n";
 while(cin>>t){
  Check a;for(auto&v:a.u){if(!(cin>>v))return 2;assert(v>0&&v<=4*G);}
  int n;if(!(cin>>n)||n<1||n>705)return 3;
  while(n--){
    V v{};I p=0;
    for(auto&x:v){I m;if(!(cin>>m))return 4;assert(m>=p && m<=4*G);x=m-p;p=m;}
    a.w.push_back(v);
  }
  a.solve(t);cout.flush();
 }
}

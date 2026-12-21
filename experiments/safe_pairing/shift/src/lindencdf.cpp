#include "birchassign.cpp"
#include <vector>
extern "C" double index_policy(const double* s,double lambda,const double* x, int N, const int* I,
                            const double* U, int seed, int mode,
                            double* hist, int* edges) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Support graph;
    if (!x || !I || !U || !hist || !edges || N < 0 || mode < 0 ||
        mode > 7 || !graph.build(I)) return -1.0;
    int rows[n], cols[n], chosen[n], count[m] = {};
    std::iota(rows, rows+n, 0);
    std::iota(cols, cols+n, 0);
    double sum[m] = {}, w[m], val[n]={}, lag[n]={}, seen[n]={};
    double H[n][64]={};
    std::mt19937_64 rng(static_cast<std::uint64_t>(seed) + 84000000ULL);
    const double scale = mode == 0 ? 1.0 : 0.25;
    for (int t = 0; t < N; ++t) {
        if(mode>=4){
            double b[n],f[n];
            for(int i=0;i<n;i++){b[i]=(1+val[i])/(seen[i]+2);f[i]=(1+lag[i])/(seen[i]+2);}
            for(int e=0;e<m;e++){
                int i=I[2*e],j=I[2*e+1];
                double h=b[i]-b[j];
                w[e]=(h*h+2*lambda*(1-std::abs(f[i]-f[j])))/(1+2*lambda);
                if(mode>=6){
                  double cross=0.;
                  for(int r=0;r<64;r++)cross+=(H[i][r]+1)*(H[j][r]+1);
                  cross/=64*(seen[i]+2)*(seen[j]+2);
                  w[e]=mode==6?(-2*b[i]*b[j]+4*lambda*cross)/(1+2*lambda):cross;
                }
                if(mode==5) w[e]=(sum[e]+2*w[e])/(count[e]+2)+.25*std::sqrt(2*std::log(1.+t)/(count[e]+2));
            }
        } else if (mode == 2) {
            for (int e = 0; e < m; ++e) {
                const double z = std::gamma_distribution<double>(1.0+sum[e])(rng);
                const double y = std::gamma_distribution<double>(1.0+count[e]-sum[e])(rng);
                w[e] = z / (z+y);
            }
        } else {
            const double logterm = 2.0 * std::log(t+1.0);
            for (int e = 0; e < m; ++e) {
                w[e] = count[e] == 0 ? 1.e5 :
                    sum[e]/count[e] + scale*std::sqrt(logterm/count[e]);
            }
            if (mode == 3) {
                std::shuffle(rows, rows+n, rng);
                std::shuffle(cols, cols+n, rng);
            }
        }
        const std::size_t k = static_cast<std::size_t>(t);
        if (!solve(graph, w, rows, cols, hist+k*m, chosen)) return -2.0;
        const double draw = U[3*k];
        if (!(draw >= 0.0 && draw < 1.0)) return -3.0;
        const int e = chosen[static_cast<int>(n*draw)];
        edges[t] = e;
        // Only the two paid endpoints are accessed.
        const double diff = x[k*n+I[2*e]] - x[k*n+I[2*e+1]];
        const int i=I[2*e],j=I[2*e+1];
        for(int v:{i,j}){seen[v]++;val[v]+=x[k*n+v];lag[v]+=s[k*n+v]; if(mode>=6)for(int r=0;r<64;r++)H[v][r]+=(s[k*n+v]>(r+.5)/64);}
        const double r = (diff*diff+2*lambda*(1-std::abs(s[k*n+i]-s[k*n+j])))/(1+2*lambda);
        if (!(r >= 0.0 && r <= 1.0)) return -3.0;
        ++count[e];
        if (mode == 2) {
            const double coin = U[3*k+1];
            if (!(coin >= 0.0 && coin < 1.0)) return -3.0;
            sum[e] += r > coin;
        } else {
            sum[e] += r;
        }
    }
    return std::chrono::duration<double>(Clock::now()-start).count();
}

using namespace std;
extern "C" double matpol(const double*s0,double lambda,const double*x,int N,int n,const int*I,int m,const double*Q,int K,
 const double*U,const int*order,int mode,int warm,int*arm,double*y) {
 auto begin=chrono::steady_clock::now();
 vector<int> cnt(K);vector<double> sums(K),ix(K,1e12),A(K*m);
 for(int k=0;k<K;k++) {
   double a=0;
   for(int j=0;j<m;j++){a+=Q[k*m+j];A[k*m+j]=min(1.,a);}
   if(abs(a-1)>1e-9)return -1.;
   A[(k+1)*m-1]=1.;
 }
 int winner=-1;
 for(int t=0;t<N;t++){
   int h=order[0];double best=-1e20;
   if(mode==4 && winner>=0)h=winner;
   else{
    for(int j=0;j<K;j++){
     int k=order[j];double score=ix[k];
     if(mode==1&&cnt[k])score=sums[k]/cnt[k]+sqrt(2*log(t+1)/cnt[k]);
     if(mode==4)score=t<warm*K?-cnt[k]:sums[k]/max(1,cnt[k]);
     if(mode==7&&cnt[k]<warm)score=1e12-cnt[k];
     if(score>best){best=score;h=k;}
    }
    if(mode==4 && t>=warm*K)winner=h;
   }
   int e=upper_bound(A.begin()+h*m,A.begin()+(h+1)*m,U[t*3])-A.begin()-h*m;
   if(e>=m||Q[h*m+e]<=0)return -2.;
   double a=x[t*n+I[2*e]],b=x[t*n+I[2*e+1]];
   double r=((a-b)*(a-b)+2*lambda*(1-abs(s0[t*n+I[2*e]]-s0[t*n+I[2*e+1]])))/(1+2*lambda);
   arm[t]=h;y[t]=(a+b)*.5;
   sums[h]+=mode==5?r:(U[t*3+1]<r);
   double s=++cnt[h];
   double add=(mode==2||mode==5)?.25:mode==6?.5:mode==3||mode==7?0:1;
   ix[h]=sums[h]/s+add*sqrt(max(0.,log(N/(K*s)))/s);
 }
 return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}

// Exhaustive evaluation for 50 alternatives and exactly 5 eligible per person.
// The local graph on 5 vertices has 10 possible edges, represented by bits.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef SCIPY
#define dpotrf_ scipy_dpotrf_
#define dpotri_ scipy_dpotri_
#endif
extern "C" {
void dpotrf_(const char*,const int*,double*,const int*,int*);
void dpotri_(const char*,const int*,double*,const int*,int*);
}
namespace {
using namespace std;
constexpr int N=50, M=5, E=10, ALL=(1<<E)-1;
using Vec=array<double,N>;
struct Mat { double a[N][N]; };
struct Link { int i,j; };
constexpr Link edges[E]={{0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}};
int pop(int x){return __builtin_popcount((unsigned)x);}
int bit(int x){return __builtin_ctz((unsigned)x);}
struct Domain{
    int q,low,high; bool feasible[1024]={}; vector<int> finals;
    // Lookup for every prefix, including every possible next batch.
    vector<int> next[1024][7];
    Domain(int q_,int l,int u):q(q_),low(l?2*q/5:0),high(u?(2*q+4)/5:min(4,q)){
        for(int s=0;s<=ALL;s++)if(pop(s)==q){
            int d[5]={};
            for(int k=0;k<E;k++)if(s>>k&1){d[edges[k].i]++;d[edges[k].j]++;}
            if(*min_element(d,d+5)<low||*max_element(d,d+5)>high)continue;
            finals.push_back(s);
            for(int h=s;h;h=(h-1)&s)feasible[h]=true;
            feasible[0]=true;
        }
        for(int h=0;h<=ALL;h++)if(feasible[h]){
            int free=ALL^h;
            for(int a=free;a;a=(a-1)&free)if(feasible[h|a])next[h][pop(a)].push_back(a);
        }
    }
};
const Domain& domain(int q,int l,int u){
    static vector<Domain*> memory(28,nullptr);
    int ix=q*4+l*2+u;
    if(!memory[ix])memory[ix]=new Domain(q,l,u);
    return *memory[ix];
}
struct DS{
    int r[N],n=N;
    DS(){iota(r,r+N,0);}
    int find(int a){while(a!=r[a]){r[a]=r[r[a]];a=r[a];}return a;}
    void unite(int a,int b){a=find(a); b=find(b);if(a!=b){r[a]=b;--n;}}
};
struct Pair {int i,j,n,wins; double p,mass;};
struct State {
    int *W; int used[N]={},pos[N][N]={},t=0,conn=-1,sw=-1,updates=0,fitcount=0;
    long long evaluations=0;
    Vec beta={};
    Mat V;
    DS ds;
    vector<Pair> pairs;
    double maxgrad=0;
    explicit State(int *w):W(w){pairs.reserve(N*(N-1)/2);}
    void add(int i,int j,bool won){
        ++W[(won?i:j)*N+(won?j:i)];used[i]++;used[j]++;++t;
        ds.unite(i,j);
        if(!pos[i][j]){pairs.push_back({i,j,0,0,0.,0.});pos[i][j]=int(pairs.size());}
        auto &a=pairs[pos[i][j]-1];a.n++;a.wins+=won;
    }
    // Reduced Fisher information, with the last item fixed. LAPACK's
    // lower triangle in column-major is upper in this C++ layout.
    double evaluate(const Vec& b,Vec& grad,Mat& S){
        constexpr int p=N-1;
        fill(grad.begin(),grad.end(),0);
        for(auto &row:S.a)fill(row,row+N,0.);
        double value=0;
        for(auto &e:pairs){
            double d=b[e.i]-b[e.j],z=exp(-fabs(d));
            e.p=(d>=0?1.:z)/(1+z);e.mass=e.n*z/((1+z)*(1+z));
            value+=(d>=0?(e.wins-e.n):e.wins)*d-e.n*log1p(z);
            S.a[e.i][e.i]+=e.mass;S.a[e.j][e.j]+=e.mass;
            S.a[e.i][e.j]=-e.mass;
        }
        int err=0;
        dpotrf_("L",&p,&S.a[0][0],&N,&err);
        if(err)return -INFINITY;
        for(int i=0;i<p;i++)value+=log(S.a[i][i]);
        dpotri_("L",&p,&S.a[0][0],&N,&err);
        if(err)return -INFINITY;
        S.a[p][p]=0;
        for(int i=0;i<p;i++){
            S.a[i][p]=0;
            for(int j=0;j<i;j++)S.a[i][j]=S.a[j][i];
        }
        for(auto &e:pairs){
            int i=e.i,j=e.j;
            double h=e.mass*(S.a[i][i]+S.a[j][j]-2*S.a[i][j]);
            double score=e.wins-e.n*e.p+(.5-e.p)*h;
            grad[i]+=score;grad[j]-=score;
        }
        return value;
    }
    static double norm(const Vec &v){
        double mx=0;
        for(int i=0;i<N-1;i++)mx=max(mx,abs(v[i]));
        return mx;
    }
    // Analytic negative Hessian of the penalized likelihood.
    // Used only if the ordinary and damped scoring paths do not converge.
    // The optimizing objective and the score tolerance stay unchanged.
    bool newton(const Vec& g, Vec& dir){
        Mat A={};
        auto add=[&](int i,int j,int k,int l,double v){
            A.a[i][k]+=v;A.a[j][l]+=v;A.a[i][l]-=v;A.a[j][k]-=v;
        };
        for(auto &e:pairs){
            int i=e.i,j=e.j;
            double h=e.mass*(V.a[i][i]+V.a[j][j]-2*V.a[i][j]),u=1-2*e.p;
            add(i,j,i,j,e.mass+h*(e.mass/e.n-.5*u*u));
            for(auto &f:pairs){
                int k=f.i,l=f.j;
                double v=V.a[i][k]-V.a[j][k]-V.a[i][l]+V.a[j][l];
                add(i,j,k,l,.5*e.mass*f.mass*u*(1-2*f.p)*v*v);
            }
        }
        int err=0;constexpr int p=N-1;
        for(double damping:{0.,1.e-9,1.e-7,1.e-5,.001,.01,.1,1.,10.}){
            Mat B=A;
            for(int i=0;i<p;i++)B.a[i][i]+=damping;
            dpotrf_("L",&p,&B.a[0][0],&N,&err);
            if(err)continue;
            dpotri_("L",&p,&B.a[0][0],&N,&err);
            if(err)continue;
            dir.fill(0);
            for(int i=0;i<p;i++)for(int j=0;j<p;j++)
                dir[i]+=B.a[min(i,j)][max(i,j)]*g[j];
            return true;
        }
        return false;
    }
    void fit(){
        fitcount++;
        Vec g,trial,gt;
        Mat tmp;
        for(int start=0;start<6;start++){
            if(start && start!=4)beta.fill(0.);
            double val=evaluate(beta,g,V);
            for(int step=0;step<(start<2?300:3000);step++){
                if(!isfinite(val))break;
                double ng=norm(g);
                if(ng<=1.e-9){
                    maxgrad=max(maxgrad,ng);
                    // P I^{-1} P on the zero-sum subspace
                    Vec av;
                    for(int i=0;i<N;i++)av[i]=accumulate(V.a[i],V.a[i]+N,0.0)/N;
                    double mean=accumulate(av.begin(),av.end(),0.)/N;
                    for(int i=0;i<N;i++)for(int j=0;j<N;j++)V.a[i][j]+=mean-av[i]-av[j];
                    return;
                }
                Vec change;
                if(start>=4){if(!newton(g,change))break;}
                else for(int i=0;i<N;i++)change[i]=inner_product(V.a[i],V.a[i]+N,g.begin(),0.);
                double slope=inner_product(g.begin(),g.end(),change.begin(),0.);
                bool advanced=false;
                for(double a=(start<2||start>=4?1.:(start==2?.5:.25));a>1.e-9;a*=.5){
                    for(int i=0;i<N;i++)trial[i]=beta[i]+a*change[i];
                    double v=evaluate(trial,gt,tmp);
                    if(isfinite(v)&&((v>=val+.02*a*slope&&v>val+1.e-11)||
                                   (v>=val-1.e-10&&norm(gt)<ng*(1.-.01*a)))){
                        beta=trial;g=gt;V=tmp;val=v;advanced=true;break;
                    }
                }
                if(!advanced)break;
            }
        }
        throw runtime_error("Firth score did not converge");
    }
};
// For any candidate, compare the exact change of A or D using the matrix
// determinant lemma and the Woodbury identity. There is no local search.
struct Scorer{
    double G[E][E],H[E][E],w[E];
    int rule;
    Scorer(const State& s,const int *v,int c):rule(c){
        for(int k=0;k<E;k++){
            int i=v[edges[k].i],j=v[edges[k].j];
            double a=exp(-fabs(s.beta[i]-s.beta[j]));
            w[k]=sqrt(a)/(1.+a);
        }
        double proj[E][N];
        for(int k=0;k<E;k++){
            int i=v[edges[k].i],j=v[edges[k].j];
            for(int p=0;p<N;p++)proj[k][p]=w[k]*(s.V.a[i][p]-s.V.a[j][p]);
            for(int l=0;l<=k;l++){
                G[k][l]=G[l][k]=(k==l)+w[l]*(proj[k][v[edges[l].i]]-proj[k][v[edges[l].j]]);
                if(!rule)H[k][l]=H[l][k]=inner_product(proj[k],proj[k]+N,proj[l],0.);
            }
        }
    }
    double gain(int mask)const{
        if(!(mask&(mask-1))){int i=bit(mask);return rule?log(G[i][i]):H[i][i]/G[i][i]/N;}
        int ids[6],q=0;
        for(int m=mask;m;m&=m-1)ids[q++]=bit(m);
        double A[6][6],B[6][6],gain=0;
        for(int i=0;i<q;i++)for(int j=i;j<q;j++){
            A[i][j]=G[ids[i]][ids[j]];
            if(!rule)B[i][j]=H[ids[i]][ids[j]];
        }
        // Gaussian elimination of G and congruence transformation of H.
        for(int i=0;i<q;i++){
            double d=A[i][i];
            gain+=rule?log(d):B[i][i]/d;
            for(int j=i+1;j<q;j++){
                double f=A[i][j]/d;
                for(int k=j;k<q;k++){
                    if(!rule) B[j][k]-=f*B[i][k]+(A[i][k]/d)*(B[i][j]-f*B[i][i]);
                    A[j][k]-=f*A[i][k];
                }
            }
        }
        return rule?gain:gain/N;
    }
    template<class RNG>
    int choose(const vector<int>& choices,RNG& rng,State& s)const{
        if(choices.empty())throw runtime_error("empty");
        s.evaluations+=choices.size();
        if(choices.size()==1)return choices.front();
        double best=-INFINITY,values[252];int n=0;
        for(int a:choices){double g=gain(a);values[n++]=g;best=max(best,g);}
        int ids[252],nt=0;
        for(int i=0;i<n;i++)if(values[i]>=best-1.e-11)ids[nt++]=choices[i];
        if(!nt)throw runtime_error("nonfinite gain");
        return ids[uniform_int_distribution<int>(0,nt-1)(rng)];
    }
};
int sequential(State& s,const Domain& d,const int *v,int prefix,int b,bool rnd,mt19937_64 &rng){
    DS tmp=s.ds;
    int local[N];copy(s.used,s.used+N,local);
    int mask=0;
    for(int step=0;step<b;step++){
        int best=1000000000,nt=0,ids[E];
        for(int a:d.next[prefix|mask][1]){
            auto e=edges[bit(a)];int i=v[e.i],j=v[e.j];
            int key=rnd?0:(tmp.find(i)==tmp.find(j)?10000000:0)+1000*(local[i]+local[j])+s.W[i*N+j]+s.W[j*N+i];
            if(key<best){nt=0;best=key;}
            if(key==best)ids[nt++]=a;
        }
        if(!nt)throw runtime_error("empty prefix");
        int a=ids[uniform_int_distribution<int>(0,nt-1)(rng)];mask|=a;
        auto e=edges[bit(a)];int i=v[e.i],j=v[e.j];
        tmp.unite(i,j);local[i]++;local[j]++;
    }
    return mask;
}
}
extern "C" int survey_with_trace(int people,int q,int S,int L,int U,int C,int batch,int h,
                      const int* sets,const uint8_t* answers,const uint64_t* seeds,
                      int *W,long long* out,double* estimates,
                      int *questions, double *scores){
    try{
        if(q<1||q>6||batch<1)return 9;
        const Domain& d=domain(q,L,U);
        State s(W);
        for(int t=0;t<people;t++){
            const int *v=sets+t*M;
            int prefix=0;
            while(pop(prefix)<q){
                int left=q-pop(prefix),b=min(batch,left);
                mt19937_64 rng(seeds[t]+pop(prefix)*uint64_t(100003));
                int mask;
                if(s.sw<0||C==2)mask=sequential(s,d,v,prefix,b,s.sw>=0,rng);
                else{
                    s.fit();
                    Scorer eval(s,v,C);
                    mask=eval.choose(d.next[prefix][S?left:b],rng,s);
                    if(S&&left>b){
                        vector<int> targets;
                        for(int a=mask;a;a=(a-1)&mask)if(pop(a)==b)targets.push_back(a);
                        mask=eval.choose(targets,rng,s);
                    }
                }
                if((mask&prefix)||pop(mask)!=b||!d.feasible[mask|prefix])return 2;
                prefix|=mask;
                for(int a=mask;a;a&=a-1){
                    auto e=edges[bit(a)];int i=v[e.i],j=v[e.j];
                    // Observe the already chosen pair and pre-response estimates.
                    if (questions) {
                        questions[2*s.t]=i;
                        questions[2*s.t+1]=j;
                    }
                    if (scores && C!=2 && s.sw>=0)
                        copy(s.beta.begin(),s.beta.end(),scores+N*s.t);
                    s.add(i,j,answers[(t*N+i)*N+j]);
                }
                s.updates++;
                if(!s.ds.n)return 4;
                if(s.ds.n==1&&s.conn<0)s.conn=s.t;
                if(s.conn>=0&&s.sw<0&&*min_element(s.used,s.used+N)>=h)s.sw=s.t;
            }
            if(find(d.finals.begin(),d.finals.end(),prefix)==d.finals.end())return 5;
        }
        if(s.conn>=0){
            s.fit();double mean=accumulate(s.beta.begin(),s.beta.end(),0.)/N;
            for(int i=0;i<N;i++)estimates[i]=s.beta[i]-mean;
        }
        out[0]=s.t;out[1]=s.conn;out[2]=s.sw;out[3]=s.updates;out[4]=s.fitcount;
        out[5]=s.evaluations;out[6]=d.finals.size();estimates[N]=s.maxgrad;
        return 0;
    }catch(...){return 1;}
}
extern "C" int survey(int people,int q,int S,int L,int U,int C,int batch,int h,
                      const int* sets,const uint8_t* answers,const uint64_t* seeds,
                      int *W,long long* out,double* estimates){
    return survey_with_trace(people,q,S,L,U,C,batch,h,sets,answers,seeds,
                             W,out,estimates,nullptr,nullptr);
}
extern "C" double check_gain(int rule,int mask,double* beta,double* covariance){
    State s(nullptr);int v[5]={0,1,2,3,4};
    for(int i=0;i<N;i++){
        s.beta[i]=beta[i];for(int j=0;j<N;j++)s.V.a[i][j]=covariance[i*N+j];
    }
    return Scorer(s,v,rule).gain(mask);
}

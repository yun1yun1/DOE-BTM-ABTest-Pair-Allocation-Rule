// One pair at a time under the original quota and both exposure bounds.
// All pairs are scored. A sorted search checks completion without a work cap.
#include "exact.cpp"
namespace {
using Bits=uint64_t;
int countbits(Bits a){return __builtin_popcountll(a);}
int indexof(Bits a){return __builtin_ctzll(a);}
Bits flag(int i){return uint64_t(1)<<i;}
struct Completion{
    Bits adj[N+1]={};int need[N+1]={};
    bool branch(Bits active,int v,const int *options,int len,int k){
        if(!k)return solve(active);
        for(int p=0;p<=len-k;p++){
            int j=options[p];--need[j];
            bool ok=branch(active,v,options+p+1,len-p-1,k-1);
            ++need[j];
            if(ok)return true;
        }
        return false;
    }
    bool solve(Bits active){
        for(Bits a=active;a;a&=a-1){
            int i=indexof(a);if(!need[i])active^=flag(i);
        }
        if(!active)return true;
        int best=-1,slack=100;
        for(Bits a=active;a;a&=a-1){
            int i=indexof(a);int avail=countbits(adj[i]&active);
            if(need[i]>avail)return false;
            if(avail-need[i]<slack){best=i;slack=avail-need[i];}
        }
        int opts[N+1],len=0;
        for(Bits a=active&adj[best];a;a&=a-1)opts[len++]=indexof(a);
        if(slack)sort(opts,opts+len,[&](int i,int j){return need[i]>need[j];});
        return branch(active^flag(best),best,opts,len,need[best]);
    }
};
// Lift a degree interval of width one into an exact degree problem.
// An auxiliary edge marks a vertex that will finish one below its upper bound.
bool possible(int m,int q,int used,const Bits* taken){
    int lo=2*q/m,hi=(2*q+m-1)/m,rem=q-used,spare=-2*rem;
    Completion check;
    Bits all=flag(m)-1;
    for(int i=0;i<m;i++){
        int d=countbits(taken[i]);
        if(d>hi||d+rem<lo)return false;
        check.need[i]=hi-d;
        spare+=hi-d;
        check.adj[i]=all & ~(flag(i)|taken[i]);
        if(d<hi&&hi>lo){check.adj[i]|=flag(m);check.adj[m]|=flag(i);}
    }
    if(spare<0||spare>countbits(check.adj[m]))return false;
    if(!rem)return true;
    check.need[m]=spare;
    return check.solve(all|flag(m));
}
struct Option{int a,b;double value;};
}
extern "C" int check_possible(int m,int q,int used,const Bits* a){return possible(m,q,used,a);}
extern "C" int original(int people,int cap,int c,const uint8_t *sets,const uint8_t *answers,
                         const uint64_t *seeds,int *W,long long* out,double *estimates){
    try{
        State s(W);
        int forced=0,checked=0,allpairs=0,integral=0;
        for(int t=0;t<people;t++){
            int ids[N],m=0;
            for(int i=0;i<N;i++)if(sets[t*N+i])ids[m++]=i;
            if(m<2)continue;
            const int q=min(cap,m*(m-1)/2),hi=(2*q+m-1)/m;
            if(q==m*(m-1)/2)++allpairs;
            else if((2*q)%m==0)++integral;
            Bits taken[N]={};
            vector<Option> options;
            for(int used=0;used<q;used++){
                mt19937_64 rng(seeds[t]+uint64_t(100003)*used);
                if(s.conn>=0&&c!=2)s.fit();
                options.clear();
                for(int a=0;a<m;a++)if(countbits(taken[a])<hi)
                for(int b=a+1;b<m;b++)if(!(taken[a]&flag(b))&&countbits(taken[b])<hi){
                    int i=ids[a],j=ids[b];
                    double gain=0;
                    if(s.conn<0){
                        gain=-((s.ds.find(i)==s.ds.find(j)?100000000:0)+
                               10000*(s.used[i]+s.used[j])+s.W[i*N+j]+s.W[j*N+i]);
                    }else if(c!=2){
                        double z=exp(-fabs(s.beta[i]-s.beta[j])),w=z/((1+z)*(1+z));
                        double v=s.V.a[i][i]+s.V.a[j][j]-2*s.V.a[i][j];
                        if(c==1)gain=log1p(w*v);
                        else{
                            double norm=0;
                            for(int k=0;k<N;k++){double d=s.V.a[i][k]-s.V.a[j][k];norm+=d*d;}
                            gain=w*norm/(N*(1+w*v));
                        }
                        s.evaluations++;
                    }
                    options.push_back({a,b,gain});
                }
                shuffle(options.begin(),options.end(),rng);
                if(s.conn<0||c!=2)stable_sort(options.begin(),options.end(),[](Option a,Option b){return a.value>b.value;});
                bool ok=false;
                for(auto o:options){
                    int a=o.a,b=o.b;
                    taken[a]|=flag(b);taken[b]|=flag(a);checked++;
                    if(q==m*(m-1)/2||possible(m,q,used+1,taken)){
                        int i=ids[a],j=ids[b];
                        s.add(i,j,answers[(t*N+i)*N+j]);
                        if(s.ds.n==1&&s.conn<0)s.conn=s.sw=s.t;
                        ok=true;break;
                    }
                    taken[a]^=flag(b);taken[b]^=flag(a);
                }
                if(!ok)return 2;
            }
            for(int i=0;i<m;i++)if(countbits(taken[i])<2*q/m||countbits(taken[i])>hi)return 5;
        }
        if(s.conn>=0){
            s.fit();double mean=accumulate(s.beta.begin(),s.beta.end(),0.)/N;
            for(int i=0;i<N;i++)estimates[i]=s.beta[i]-mean;
        }
        out[0]=s.t;out[1]=s.conn;out[2]=s.fitcount;out[3]=s.evaluations;
        out[4]=checked;out[5]=allpairs;out[6]=integral;estimates[N]=s.maxgrad;
        return 0;
    }catch(...){return 1;}
}

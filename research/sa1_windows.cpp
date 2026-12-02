// SA1: joint live-output instruction-window synthesis, written independently.
// Portable C++17; same P/R wire format as our existing LNS driver.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using U = unsigned long long;
using Wide = __uint128_t;
struct Step { char op; U a,b,v; };
struct Puzzle { string id; vector<U> starts,targets; U limit; int regs; vector<array<int,4>> tape; };
double tick(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
bool calc(char op,U a,U b,U lim,U& v){
    if(op=='+'){if((Wide)a+b>lim)return false;v=a+b;}
    else if(op=='-'){if(a<=b)return false;v=a-b;}
    else if(op=='*'){if((Wide)a*b>lim)return false;v=a*b;}
    else {if(!b||a%b)return false;v=a/b;}
    return v>0&&v<=lim;
}
vector<Step> inverse(U t,U x,U lim){
    vector<Step> z;
    if(t>x)z.push_back({'+',t-x,x,t});
    if((Wide)t+x<=lim)z.push_back({'-',t+x,x,t});
    if(x>t)z.push_back({'-',x,x-t,t});
    if(x>1&&t%x==0)z.push_back({'*',t/x,x,t});
    if(x>1&&(Wide)t*x<=lim)z.push_back({'/',t*x,x,t});
    if(x>t&&x%t==0)z.push_back({'/',x,x/t,t});
    return z;
}
struct Bank {
    vector<U> base,values; unordered_map<U,Step> first; set<U> present; U lim;
    Bank(vector<U> b,U l):base(b),lim(l){
        sort(base.begin(),base.end());base.erase(unique(base.begin(),base.end()),base.end());
        present.insert(base.begin(),base.end());
        for(U a:base)for(U b:base)for(char op:string("+-*/")){
            U v;if(calc(op,a,b,lim,v)&&!present.count(v)&&!first.count(v)){
                first.emplace(v,Step{op,a,b,v});values.push_back(v);
            }
        }
    }
    bool one(U t,Step& out)const{
        auto it=first.find(t);if(it==first.end())return false;out=it->second;return true;
    }
    bool solve(U t,int budget,vector<Step>& out)const{
        out.clear();if(present.count(t))return true;
        Step s;if(budget<1)return false;
        if(one(t,s)){out={s};return true;}if(budget<2)return false;
        for(U x:base)for(auto q:inverse(t,x,lim)){
            U w=q.a==x?q.b:q.a;
            if(one(w,s)){out={s,q};return true;}
        }
        // A new intermediate can occupy both input slots in the final operation.
        if(t%2==0&&one(t/2,s)){out={s,{'+',t/2,t/2,t}};return true;}
        U sq=sqrtl((long double)t);while((Wide)sq*sq>t)--sq;while((Wide)(sq+1)*(sq+1)<=t)++sq;
        if((Wide)sq*sq==t&&one(sq,s)){out={s,{'*',sq,sq,t}};return true;}
        if(budget<3)return false;
        for(U x:values)for(auto q:inverse(t,x,lim)){
            U w=q.a==x?q.b:q.a;Step r;
            if(one(w,r)){out={first.at(x)};if(w!=x)out.push_back(r);out.push_back(q);return true;}
        }
        for(U x:base)for(auto q:inverse(t,x,lim)){
            U w=q.a==x?q.b:q.a;
            for(U y:base)for(auto r:inverse(w,y,lim)){
                U u=r.a==y?r.b:r.a;
                if(one(u,s)){out={s,r,q};return true;}
            }
        }
        return false;
    }
};
vector<Step> trace(const Puzzle& p,const vector<array<int,4>>& tape,vector<vector<U>>* states=nullptr){
    vector<U> r(p.regs,0);copy(p.starts.begin(),p.starts.end(),r.begin());vector<Step> out;
    if(states){states->clear();states->push_back(r);}
    for(auto in:tape){U v=0;calc(char(in[0]),r[in[1]],r[in[2]],p.limit,v);out.push_back({char(in[0]),r[in[1]],r[in[2]],v});r[in[3]]=v;if(states)states->push_back(r);}
    return out;
}
// Replay symbolic values into occurrence nodes, discard dead nodes, then allocate
// registers by final use. Targets are observations, so they need no pinned register.
bool emit(const Puzzle& p,const vector<Step>& steps,vector<array<int,4>>& tape){
    struct Node {Step s;int a,b,start;};vector<Node> n;unordered_map<U,int> last,root;
    for(int k=0;k<(int)p.starts.size();++k){U v=p.starts[k];if(last.count(v))continue;int id=n.size();n.push_back({{'?',0,0,v},-1,-1,k});last[v]=id;root[v]=id;}
    for(auto s:steps){if(!last.count(s.a)||!last.count(s.b))return false;int a=last[s.a],b=last[s.b],id=n.size();n.push_back({s,a,b,-1});last[s.v]=id;if(!root.count(s.v))root[s.v]=id;}
    vector<int> keep(n.size(),0),uses(n.size(),0),stack;
    for(U t:p.targets){if(!root.count(t))return false;stack.push_back(root[t]);}
    while(!stack.empty()){int z=stack.back();stack.pop_back();if(keep[z])continue;keep[z]=1;if(n[z].start<0){stack.push_back(n[z].a);stack.push_back(n[z].b);}}
    for(int z=0;z<(int)n.size();++z)if(keep[z]&&n[z].start<0){++uses[n[z].a];++uses[n[z].b];}
    vector<int> reg(n.size(),-1);set<int> free;for(int k=0;k<p.regs;++k)free.insert(k);
    for(int z=0;z<(int)n.size();++z)if(n[z].start>=0&&uses[z]){reg[z]=n[z].start;free.erase(reg[z]);}
    tape.clear();
    for(int z=0;z<(int)n.size();++z)if(keep[z]&&n[z].start<0){
        int a=n[z].a,b=n[z].b,ra=reg[a],rb=reg[b];if(ra<0||rb<0)return false;
        for(int x:{a,b})if(--uses[x]==0)free.insert(reg[x]);
        if(free.empty())return false;int d=*free.begin();free.erase(d);reg[z]=d;
        tape.push_back({int(n[z].s.op),ra,rb,d});if(!uses[z])free.insert(d);
    }
    return true;
}
bool valid(const Puzzle& p,const vector<array<int,4>>& tape){
    vector<U> r(p.regs,0);copy(p.starts.begin(),p.starts.end(),r.begin());set<U> need(p.targets.begin(),p.targets.end());for(U v:p.starts)need.erase(v);
    for(auto in:tape){U v;if(in[1]<0||in[2]<0||in[3]<0||in[1]>=p.regs||in[2]>=p.regs||in[3]>=p.regs||!r[in[1]]||!r[in[2]]||!calc(char(in[0]),r[in[1]],r[in[2]],p.limit,v))return false;r[in[3]]=v;need.erase(v);}
    return need.empty();
}
vector<vector<Step>> synth(const Bank& bank,vector<U> need,int budget){
    vector<vector<Step>> proposals;sort(need.begin(),need.end());
    do {
        vector<U> b=bank.base;vector<Step> all;bool good=true;
        for(int k=0;k<(int)need.size();++k){
            Bank part(b,bank.lim);vector<Step> sol;
            if(!part.solve(need[k],min(3,budget-int(all.size())-int(need.size())+k+1),sol)){good=false;break;}
            for(auto s:sol){all.push_back(s);b.push_back(s.v);}
        }
        if(good&&(int)all.size()<=budget)proposals.push_back(all);
    }while(next_permutation(need.begin(),need.end()));
    if(need.size()>1&&budget>=(int)need.size()+1){
        for(U h:bank.values){
            vector<Step> all{bank.first.at(h)};bool good=true;
            for(U t:need){if(t==h)continue;Step s;if(bank.one(t,s)){all.push_back(s);continue;}
                bool found=false;for(auto q:inverse(t,h,bank.lim)){U w=q.a==h?q.b:q.a;if(bank.present.count(w)){all.push_back(q);found=true;break;}}
                if(!found){good=false;break;}
            }
            if(good&&(int)all.size()<=budget){proposals.push_back(all);if(proposals.size()>=24)break;}
        }
    }
    return proposals;
}
void optimize(Puzzle& p,double seconds,unsigned seed){
    double deadline=tick()+seconds;mt19937 rng(seed);int old=p.tape.size(),tried=0,wins=0;
    while(tick()<deadline){
        vector<vector<U>> states;auto steps=trace(p,p.tape,&states);int n=steps.size();
        vector<unsigned long long> live(n+1,0);
        for(int j=n-1;j>=0;--j){auto in=p.tape[j];live[j]=(live[j+1]&~(1ULL<<in[3]))|(1ULL<<in[1])|(1ULL<<in[2]);}
        unordered_map<U,pair<int,int>> seen;
        for(U t:p.targets)seen[t]={n,-2};for(U t:p.starts)if(seen.count(t))seen[t]={-1,-1};
        for(int j=0;j<n;++j)if(seen.count(steps[j].v)){auto& z=seen[steps[j].v];z.first=min(z.first,j);z.second=max(z.second,j);}
        vector<pair<int,int>> windows;
        for(int l=0;l<n;++l)for(int w=3;w<=12&&l+w<=n;++w)windows.emplace_back(l,l+w);
        shuffle(windows.begin(),windows.end(),rng);bool changed=false;
        for(auto lr:windows){
            if(tick()>=deadline)break;int l=lr.first,r=lr.second;set<U> inputs;
            for(U v:states[l])if(v)inputs.insert(v);set<U> need;
            for(int k=0;k<p.regs;++k)if((live[r]>>k&1)&&!inputs.count(states[r][k]))need.insert(states[r][k]);
            for(auto kv:seen)if(kv.second.first>=l&&kv.second.second<r&&!inputs.count(kv.first))need.insert(kv.first);
            if(need.size()>3||int(need.size())>=r-l)continue;
            Bank bank(vector<U>(inputs.begin(),inputs.end()),p.limit);auto candidates=synth(bank,vector<U>(need.begin(),need.end()),min(r-l-1,4));++tried;
            for(auto c:candidates){
                vector<Step> work(steps.begin(),steps.begin()+l);work.insert(work.end(),c.begin(),c.end());work.insert(work.end(),steps.begin()+r,steps.end());vector<array<int,4>> result;
                if(emit(p,work,result)&&result.size()<p.tape.size()&&valid(p,result)){p.tape=result;++wins;changed=true;break;}
            }
            if(changed)break;
        }
        if(!changed)break;
    }
    cerr<<p.id<<" windows="<<tried<<" wins="<<wins<<" "<<old<<"->"<<p.tape.size()<<"\n";
}
int main(int argc,char** argv){
    double seconds=argc>1?stod(argv[1]):10;unsigned seed=argc>2?stoul(argv[2]):20261120;string tag;Puzzle p;
    while(cin>>tag){if(tag!="P")return 2;int k,m,n;cin>>p.id>>k;p.starts.resize(k);for(auto&v:p.starts)cin>>v;cin>>m;p.targets.resize(m);for(auto&v:p.targets)cin>>v;cin>>p.limit>>p.regs>>n;p.tape.resize(n);
        for(auto&in:p.tape){char op;cin>>op>>in[1]>>in[2]>>in[3];in[0]=op;}
        if(!valid(p,p.tape))return 3;optimize(p,seconds,seed++);if(!valid(p,p.tape))return 4;
        cout<<"R "<<p.id<<" "<<n<<" "<<p.tape.size()<<"\n";for(auto in:p.tape)cout<<char(in[0])<<" "<<in[1]<<" "<<in[2]<<" "<<in[3]<<"\n";cout.flush();
    }
}

// Remove the complete fan-out of expensive internal scaffolding. Search
// a new joint witness around the cut, then validate a full physical tape.
#define ELF_BLOCK_LIBRARY
#include "elf_target_blocks.cpp"

namespace exchange {

struct Patch {int rank;std::vector<int> rim;};

std::vector<Patch> cuts(const Graph& g,int budget,int variant) {
    const int n=(int)g.nodes.size();
    std::vector<std::vector<int>> uses(n);
    std::unordered_set<int> goals(g.targets.begin(),g.targets.end());
    for(int i=0;i<n;++i)if(g.nodes[i].op) {
        auto a=g.nodes[i];uses[a.a].push_back(i);if(a.a!=a.b)uses[a.b].push_back(i);
    }
    std::vector<int> hints;
    for(int i=0;i<n;++i)if(g.nodes[i].op && uses[i].size()>=2 && uses[i].size()<=7)hints.push_back(i);
    std::vector<Patch> pool;
    std::set<std::vector<int>> seen;
    auto add=[&](std::vector<int> rim,int bonus) {
        std::sort(rim.begin(),rim.end());rim.erase(std::unique(rim.begin(),rim.end()),rim.end());
        if(rim.size()<2||rim.size()>6||!seen.insert(rim).second)return;
        auto cut=make_cut(g,rim);
        int extra=cut.budget-(int)rim.size();
        if(extra<1||cut.budget>26)return;
        int rank=9*std::min(extra,11)+bonus-3*(int)rim.size();
        for(int r:rim)rank+=std::min(4,(int)uses[r].size());
        pool.push_back({rank,std::move(rim)});
    };
    for(int x:hints) {
        auto children=uses[x];
        add(children,6);
        auto rim=children;
        // Move the boundary one hop away, freeing both the shared stem and
        // a consumer when none of its other users remain on the outside.
        for(int y:children)if(!goals.count(y)&&!uses[y].empty()&&uses[y].size()<=3) {
            auto expanded=children;
            expanded.erase(std::find(expanded.begin(),expanded.end(),y));
            expanded.insert(expanded.end(),uses[y].begin(),uses[y].end());
            add(expanded,9);
            if(variant%2==1 && uses[y].size()<=2) {
                rim.erase(std::remove(rim.begin(),rim.end(),y),rim.end());
                rim.insert(rim.end(),uses[y].begin(),uses[y].end());
            }
        }
        add(rim,11);
    }
    for(int ii=0;ii<(int)hints.size();++ii)for(int jj=ii+1;jj<(int)hints.size();++jj) {
        int x=hints[ii],y=hints[jj];
        if(uses[x].size()+uses[y].size()>9)continue;
        auto common=std::any_of(uses[x].begin(),uses[x].end(),[&](int u){
            return u==y||std::binary_search(uses[y].begin(),uses[y].end(),u);
        });
        if(!common)continue;
        auto rim=uses[x];rim.insert(rim.end(),uses[y].begin(),uses[y].end());
        // If x directly feeds y, removing y itself from the rim lets their
        // connected scaffold be killed as a single transaction.
        if(!goals.count(y))rim.erase(std::remove(rim.begin(),rim.end(),y),rim.end());
        add(std::move(rim),15);
    }
    int k=std::min(budget,(int)pool.size());
    // De-correlate highly overlapping windows so the budget isn't spent on
    // near-duplicates of a single attractive shared hub.
    std::vector<int> repeats(n);
    for(int i=0;i<k;++i) {
        auto score=[&](const Patch& a) {
            int s=a.rank;
            for(int v:a.rim)s-=5*repeats[v];
            return std::make_pair(s,-(int)a.rim.size());
        };
        auto at=std::max_element(pool.begin()+i,pool.end(),[&](const Patch& a,const Patch& b){return score(a)<score(b);});
        std::iter_swap(pool.begin()+i,at);
        for(int v:pool[i].rim)++repeats[v];
    }
    pool.resize(k);
    return pool;
}

struct Proof {std::vector<Step> code;int hits=0;};

bool single(const Index& ready,Value target,Value limit,Step& out) {
    for(auto [x,_]:ready)if(inverse(target,x,limit,[&](Value y,char op,bool first){
        if(!ready.count(y))return false;
        out={target,op,first?y:x,first?x:y};return true;
    }))return true;
    return false;
}

// A reverse intersection uses every safe surviving numeric value. It allows
// new stems which did not occur in either the input trace or a donor trace.
Proof back_join(const Graph& g,const Cut& cut,Value limit,int budget,int widen) {
    Index free;
    std::vector<Value> atoms,roots;
    for(int i=0;i<(int)g.nodes.size();++i)if(cut.terminal[i]) {
        auto v=g.nodes[i].value;
        if(free.emplace(v,i).second)atoms.push_back(v);
    }
    for(int id:cut.roots)roots.push_back(g.nodes[id].value);
    struct Usage {unsigned mask=0;};
    std::unordered_map<Value,Usage> demands;
    for(int i=0;i<(int)roots.size();++i)for(Value x:atoms) {
        inverse(roots[i],x,limit,[&](Value y,char,bool){
            if(y!=roots[i] && !free.count(y))demands[y].mask|=1u<<i;
            return false;
        });
    }
    std::unordered_map<Value,Step> forward;
    forward.reserve(atoms.size()*atoms.size());
    for(int i=0;i<(int)atoms.size();++i)for(int j=0;j<=i;++j) {
        Value a=atoms[i],b=atoms[j];if(a<b)std::swap(a,b);
        for(char shape:{'+','*','-','/'})if(Value h=calculate(shape,a,b,limit);h&&!free.count(h))
            forward.try_emplace(h,Step{h,shape,a,b});
    }
    std::vector<std::tuple<int,int,Value>> ranked;
    for(auto [v,u]:demands){
        int hits=0;for(unsigned m=u.mask;m;m&=m-1)++hits;
        if(hits>=2)ranked.emplace_back(-hits,forward.count(v)?0:1,v);
    }
    std::sort(ranked.begin(),ranked.end());
    Proof answer;
    auto complete=[&](std::vector<Step> code) {
        Index ready=free;
        for(auto op:code)ready.emplace(op.x,0);
        bool progress=true;
        for(int r=0;r<(int)roots.size()&&progress;++r) {
            progress=false;
            for(Value t:roots)if(!ready.count(t)) {
                Step step{};
                if(single(ready,t,limit,step)) {
                    ready.emplace(t,0);code.push_back(step);progress=true;
                }
            }
        }
        int missing=0;Value last=0;
        for(Value t:roots)if(!ready.count(t)){++missing;last=t;}
        // Allow one output that needs two writes, as long as the first
        // witness is grounded on stable or just-emitted values.
        if(missing==1&&(int)code.size()+2<=budget) {
            Step helper{},ending{};
            for(auto [x,_]:ready) {
                if(inverse(last,x,limit,[&](Value y,char op,bool first) {
                    if(y==last||ready.count(y))return false;
                    auto it=forward.find(y);
                    if(it!=forward.end())helper=it->second;
                    else if(!widen||!single(ready,y,limit,helper))return false;
                    ending={last,op,first?y:x,first?x:y};return true;
                }))break;
            }
            if(ending.x){code.push_back(helper);code.push_back(ending);missing=0;}
        }
        if(missing||code.empty()||(int)code.size()>budget)return;
        if(answer.code.empty()||code.size()<answer.code.size())answer={std::move(code),1};
    };
    complete({});
    for(int i=0;i<std::min((int)ranked.size(),widen?42:14);++i){
        Value h=std::get<2>(ranked[i]);
        if(auto it=forward.find(h);it!=forward.end()){complete({it->second});continue;}
        if(!widen || (int)roots.size()+2>budget)continue;
        for(Value x:atoms) {
            if(inverse(h,x,limit,[&](Value y,char op,bool first){
                auto it=forward.find(y);
                if(it==forward.end()||y==h)return false;
                complete({it->second,{h,op,first?y:x,first?x:y}});return true;
            }))break;
        }
    }
    if(widen>=2) {
        // Solve the union of several one-write helper bundles.  Each bundle
        // may serve any subset of the outstanding roots.  The beam above
        // reserves one helper at a time; this table can buy complementary
        // helpers that only make sense when chosen together.
        struct Bundle {unsigned hits=0;Step stem{};std::array<Step,6> root{};};
        std::unordered_map<Value,Bundle> b;
        unsigned all=(1u<<roots.size())-1,ready0=0;
        std::vector<Step> direct;
        for(int i=0;i<(int)roots.size();++i) {
            Step step{};
            if(single(free,roots[i],limit,step)) {
                ready0|=1u<<i;direct.push_back(step);
            }
        }
        std::vector<Value> allowed=atoms;
        Index anchored=free;
        for(auto op:direct)if(anchored.emplace(op.x,0).second)allowed.push_back(op.x);
        for(int i=0;i<(int)roots.size();++i)if(!(ready0&(1u<<i))) {
            for(Value x:allowed)inverse(roots[i],x,limit,[&](Value y,char op,bool first){
                if(y==roots[i])return false;
                if(anchored.count(y)) {
                    auto& item=b[0];item.hits|=1u<<i;
                    item.root[i]={roots[i],op,first?y:x,first?x:y};
                } else if(auto it=forward.find(y);it!=forward.end()) {
                    auto& item=b[y];item.hits|=1u<<i;item.stem=it->second;
                    item.root[i]={roots[i],op,first?y:x,first?x:y};
                }
                return false;
            });
        }
        std::map<std::pair<unsigned,bool>,std::pair<Value,Bundle>> distinct;
        for(auto& [key,item]:b)if(item.hits) {
            auto k=std::make_pair(item.hits,key==0);
            if(!distinct.count(k)||distinct[k].first>key)distinct[k]={key,item};
        }
        std::vector<Script> best(all+1);
        std::vector<unsigned char> visited(all+1);
        visited[ready0]=1;best[ready0]=direct;
        for(unsigned mask=ready0;mask<=all;++mask)if(visited[mask]) {
            for(auto& [_,pair]:distinct) {
                auto& item=pair.second;
                unsigned delta=item.hits&~mask;
                if(!delta)continue;
                unsigned next=mask|delta;
                auto code=best[mask];
                if(item.stem.x && std::none_of(code.begin(),code.end(),[&](auto a){return a.x==item.stem.x;}))
                    code.push_back(item.stem);
                for(int i=0;i<(int)roots.size();++i)if(delta&(1u<<i))
                    if(std::none_of(code.begin(),code.end(),[&](auto a){return a.x==roots[i];}))code.push_back(item.root[i]);
                if(code.size()>(size_t)budget)continue;
                if(!visited[next]||code.size()<best[next].size()){
                    visited[next]=1;best[next]=std::move(code);
                }
            }
        }
        if(visited[all] && !best[all].empty() && (answer.code.empty()||best[all].size()<answer.code.size()))
            answer={std::move(best[all]),2};
    }
    return answer;
}

struct Result {Program tape;int regions=0,exact=0,beam=0,neutral=0;};

Result run(const Registers& regs,const std::vector<Value>& goals,Value limit,Program base,
           int jobs,int width,int depth,int leaves,int passes,int variant) {
    Result out{base};
    Program incumbent=base;
    for(int round=0;round<passes;++round) {
        auto g=topological_graph(recover_graph(regs,limit,goals,incumbent));
        const int logical=(int)std::count_if(g.nodes.begin(),g.nodes.end(),[](auto& x){return x.op;});
        auto todo=cuts(g,jobs,variant+round);
        bool improved=false;
        Program plateau;
        for(const auto& task:todo) {
            auto cut=make_cut(g,task.rim);
            const int cap=(int)out.tape.size()+(passes>1&&round+1<passes?1:0);
            const int allowed=std::min(20,cap-1-logical+cut.budget);
            if(allowed<(int)task.rim.size())continue;
            ++out.regions;
            auto proposed=back_join(g,cut,limit,allowed,variant>=3?2:variant>0);
            auto try_code=[&](const Script& plan,int action) {
                if(plan.empty())return;
                auto p=replace_block(g,cut,plan,limit,cap,16);
                if(!p.empty()&&p.size()<out.tape.size()) {
                    out.tape=std::move(p);improved=true;
                    if(action==0)++out.exact;else ++out.beam;
                } else if(!p.empty()&&p.size()==out.tape.size()&&plateau.empty()) {
                    plateau=std::move(p);++out.neutral;
                }
            };
            try_code(proposed.code,0);
            if(width>0&&!improved && (int)task.rim.size()<=4 && out.regions%2==1) {
                std::vector<Value> values;
                for(int r:task.rim)values.push_back(g.nodes[r].value);
                Blocks model(limit,values,terminal_values(g,cut,leaves,variant),width,depth,allowed);
                auto code=model.search();
                if(variant>=2) code=model.backward(std::min(width,5),code);
                try_code(code,1);
            }
        }
        if(improved)incumbent=out.tape;
        else if(!plateau.empty())incumbent=std::move(plateau);
        else break;
    }
    return out;
}

} // namespace exchange

int main(int argc,char** argv) {
    try {
        std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
        if(argc!=7)throw std::runtime_error("jobs width depth leaves passes variant");
        int j=std::stoi(argv[1]),w=std::stoi(argv[2]),z=std::stoi(argv[3]),l=std::stoi(argv[4]),p=std::stoi(argv[5]),m=std::stoi(argv[6]);
        local_beam::INDEX_BITS=l>85?19:18;
        local_beam::ALPHA=.26;
        std::string key;Value bound;int ns,nt,n;
        while(std::cin>>key>>bound>>ns>>nt>>n){
            if(ns<1||ns>slots||nt<1||nt>63||n<0||n>4096||bound==0||bound>=(Value(1)<<62))throw std::runtime_error("Invalid case");
            Registers reg{};std::vector<Value> goals(nt);Program input(n);
            for(int i=0;i<ns;++i)std::cin>>reg[i];for(auto& t:goals)std::cin>>t;
            for(auto& s:input)std::cin>>s.kind>>s.a>>s.b>>s.destination;
            auto out=exchange::run(reg,goals,bound,input,j,w,z,l,p,m);
            std::unordered_set<Value> done(reg.begin(),reg.end());
            for(auto op:out.tape) done.insert(execute(reg,op,bound));
            for(Value t:goals)if(!done.count(t))throw std::runtime_error("Missing goal after exchange");
            std::cout<<key<<' '<<out.tape.size()<<' '<<out.regions<<' '<<out.exact<<' '<<out.beam<<' '<<out.neutral<<'\n';
            for(auto op:out.tape)std::cout<<op.kind<<' '<<op.a<<' '<<op.b<<' '<<op.destination<<'\n';
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

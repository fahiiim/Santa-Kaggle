// SPDX-License-Identifier: Apache-2.0
// Original graph simplification and scheduling extension; conceptual sources in SOURCES.md.
#define main historical_main
#include "recovered/solver.cpp"
#undef main

int reachable(Graph &g, vector<char> *out=nullptr) {
    vector<char> live(g.nodes.size()); int count=0;
    function<void(int)> visit=[&](int i) {
        if(live[i])return; live[i]=1;
        auto r=g.nodes[i]; if(r.op) {++count;visit(r.left);visit(r.right);}
    };
    for(int t:g.goals)visit(t);
    if(out)*out=move(live); return count;
}

// Enumerate legal, acyclic one-instruction alternatives on the graph's own values.
// Judge changes by total reachable graph size, not expression-tree cost.
void simplify(Graph &g) {
    int n=g.nodes.size(); vector<vector<Recipe>> options(n);
    for(int k=0;k<n;k++) if(g.nodes[k].op) {
        I v=g.nodes[k].value;
        auto put=[&](char op,int a,I b) {
            auto it=g.at.find(b);if(it==g.at.end()||it->second>=k)return;
            options[k].push_back({v,a,it->second,op,0});
        };
        for(int a=0;a<k;a++) {
            I x=g.nodes[a].value;
            if(v>x)put('+',a,v-x);
            if(x>v)put('-',a,x-v);
            if(v%x==0)put('*',a,v/x);
            if(x%v==0)put('/',a,x/v);
        }
    }
    int score=reachable(g);
    for(int pass=0;pass<4;pass++) {
        bool changed=false; vector<char> live;reachable(g,&live);
        for(int k=n-1;k>=0;k--) if(live[k]&&g.nodes[k].op) {
            Recipe old=g.nodes[k],best=old;
            for(auto alt:options[k]) {
                if(alt.left==old.left&&alt.right==old.right&&alt.op==old.op)continue;
                // Newly required ancestors can be useful, but cannot contain k.
                g.nodes[k]=alt; int s=reachable(g);
                if(s<score) {score=s;best=alt;changed=true;}
            }
            g.nodes[k]=best;
        }
        if(!changed)break;
    }
    // Refresh rebuilding costs after rewrites, with repeated operands counted once.
    for(auto &r:g.nodes)if(r.op)r.cost=min(1000,1+g.nodes[r.left].cost+(r.left==r.right?0:g.nodes[r.right].cost));
}

vector<array<int,4>> schedule_best(Graph &g,int trials) {
    auto best=allocate(g,g.goals,0);
    auto alt0=allocate(g,g.goals,1);
    if(alt0.size()<best.size())best=move(alt0);
    mt19937 rng(20261118);
    for(int i=0;i<trials;i++) {
        auto order=g.goals;
        if(i==0) {
            reverse(order.begin(),order.end());
        } else if(i<trials/2) {
            for(int k=0;k<2+(i%4);k++){int a=rng()%order.size(),b=rng()%order.size();swap(order[a],order[b]);}
        } else {
            shuffle(order.begin(),order.end(),rng);
        }
        for(int m:{0,1}) {
            try {
                auto p=allocate(g,order,m);
                if(p.size()<best.size())best=move(p);
            } catch(...) {}
        }
    }
    return best;
}

int main(int argc,char**argv) {
    int width=argc>1?stoi(argv[1]):6, leafmax=argc>2?stoi(argv[2]):96;
    double alpha=argc>3?stod(argv[3]):.18;
    int style=argc>4?stoi(argv[4]):0, ordering=argc>5?stoi(argv[5]):0;
    int trials=argc>6?stoi(argv[6]):32;
    bool trace_mode=argc>7&&stoi(argv[7]);
    string id;I lim;int ns,nt;
    while(cin>>id>>lim>>ns>>nt) {
        Graph g;g.limit=lim;
        for(int i=0;i<ns;i++){I v;cin>>v;g.seeds.push_back(g.add(v));}
        vector<I> targets(nt);for(I &v:targets)cin>>v;
        if(trace_mode) {
            int count;cin>>count;vector<int> bank(48,-1);
            for(int i=0;i<ns;i++)bank[i]=g.seeds[i];
            unordered_set<I> target_set(targets.begin(),targets.end());
            unordered_set<I> seen_targets;
            for(int i=0;i<count;i++) {
                char op;int a,b,d;cin>>op>>a>>b>>d;
                bank[d]=g.make(op,bank[a],bank[b]);
                I val=g.nodes[bank[d]].value;
                if(target_set.count(val)&&!seen_targets.count(val)){seen_targets.insert(val);g.goals.push_back(bank[d]);}
            }
            for(int s:g.seeds) {
                I val=g.nodes[s].value;
                if(target_set.count(val)&&!seen_targets.count(val)){seen_targets.insert(val);g.goals.push_back(s);}
            }
            for(I t:targets) {
                if(!seen_targets.count(t)&&g.at.count(t)){seen_targets.insert(t);g.goals.push_back(g.at.at(t));}
            }
        } else {
            if(ordering==1)reverse(targets.begin(),targets.end());
            if(ordering>=2&&ordering<100){mt19937 rng(ordering);shuffle(targets.begin(),targets.end(),rng);}
            g.initialize(style);Dictionary dict(lim,leafmax>96?23:22);
            while(!targets.empty()) {
                vector<int> leaves;unordered_set<int> added;
                auto add=[&](int i){if(added.insert(i).second)leaves.push_back(i);};
                for(int s:g.seeds)add(s);for(int p:g.palette)add(p);
                for(auto j=g.goals.rbegin();j!=g.goals.rend()&&(int)leaves.size()<leafmax*3/4;j++)add(*j);
                for(int j=g.nodes.size()-1;j>=0&&(int)leaves.size()<leafmax;j--)add(j);
                dict.build(g,leaves);
                int chosen=0; unique_ptr<Planner> best;
                int upto=ordering>=100?targets.size():1;
                int bestcost=1000000;
                for(int i=0;i<upto;i++) {
                    if(g.at.count(targets[i])) {chosen=i;best.reset();break;}
                    auto p=make_unique<Planner>(dict,width,alpha);p->search(targets[i]);
                    int cost=p->best;
                    // Prefer shorter estimates, stable deterministic ties in target order.
                    if(cost<bestcost){bestcost=cost;chosen=i;best=move(p);}
                }
                I t=targets[chosen];
                if(!g.at.count(t)) {
                    int idx=best&&best->last>=0?best->emit(g):g.binary(t);
                    if(g.nodes[idx].value!=t)throw runtime_error("reconstruction");
                }
                g.goals.push_back(g.at.at(t));targets.erase(targets.begin()+chosen);
            }
        }
        auto best=schedule_best(g,trials);simplify(g);auto alt=schedule_best(g,trials);
        if(alt.size()<best.size())best=move(alt);
        cout<<id<<" [";
        for(int i=0;i<(int)best.size();i++){if(i)cout<<',';auto r=best[i];cout<<"[\""<<char(r[0])<<"\","<<r[1]<<','<<r[2]<<','<<r[3]<<']';}
        cout<<"]"<<endl;
    }
}

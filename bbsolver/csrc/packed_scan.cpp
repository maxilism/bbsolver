// Scan compact table and start pairs for finite crossings to send to the checker.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef __SIZEOF_INT128__
#error "The packed engine needs compiler support for 128-bit integers"
#endif

using namespace std;
using Clock = chrono::steady_clock;
using U = uint64_t;
using T = __int128;
const U cap = U(1)<<45;
const T ceiling=T(1)<<120;
static string decimal(T v) {
    string s;
    do {s+=char('0'+v%10);v/=10;} while (v);
    reverse(s.begin(),s.end()); return s;
}
const int Halt = -1, Hole = -2, Budget = -3;
const int max_steps = 200000;
const int max_runs = 131072;

static void insist(bool ok) { if (!ok) throw invalid_argument("input"); }
static int number(const string& x) {
    insist(!x.empty() && x.size() <= 9 && x.find_first_not_of("0123456789") == string::npos);
    return stoi(x);
}
static int label(string x) {
    size_t pos = string("ABCDEFGHIJKLMNOPQRSTUVWXYabcdefghijklmnopqrstuvwxyz").find(x);
    if (x.size()==1 && pos != string::npos) return int(pos);
    insist(x.size()>=4 && x.front()=='[' && x.back()==']' && x[1]!='0');
    int q = number(x.substr(1,x.size()-2));
    insist(q >= 51);
    return q;
}

struct Rule { int next, write, move; };
struct Jump { int q, d, cost; U word; };
struct Entry { U bits; int state, epoch; Jump jump; };
static Entry memo[32768];
static int serial = 0;

struct Program {
    vector<Rule> table;
    int start, symbols=0, bits=1;
    bool stop;
    Program(const string& s, const string& entry, bool before)
        : start(label(entry)),stop(before) {
        insist(!s.empty() && s.size()<=65536);
        size_t j = 0;
        while (j<s.size()) {
            if (j) insist(s.at(j++)=='_');
            int count=0;
            while(j<s.size() && s[j]!='_') {
                insist(++count<=10);
                if (s.compare(j,3,"---")==0) {
                    table.push_back({Hole,1,1});
                    j+=3;
                    continue;
                }
                char b=s.at(j++), m=s.at(j++);
                insist(b>='0' && b<='9' && (m=='L'||m=='R'));
                size_t end = j;
                if (s.at(j)=='[') {
                    end=s.find(']',j+1);
                    insist(end!=string::npos);
                }
                int q = s[j]=='Z' ? Halt : label(s.substr(j,end-j+1));
                table.push_back({q,b-'0',m=='L'?-1:1});
                j=end+1;
            }
            if (!symbols) symbols=count;
            insist(symbols>=2 && count==symbols);
        }
        insist(start<int(table.size()/symbols));
        for (auto r:table) insist(r.write<symbols && r.next<int(table.size()/symbols));
        while ((1<<bits)<symbols) ++bits;
    }
    Jump cross(int q, int d, U a, int w) const {
        int key=2*q+d;
        U h=(a^(U(key)*0xc2b2ae3d27d4eb4fULL))*0x9e3779b97f4a7c15ULL;
        auto& e=memo[h>>49];
        if (e.epoch==serial && e.bits==a && e.state==key) return e.jump;
        e.bits=a; e.state=key; e.epoch=serial;
        int i=d?w-1:0;
        const U mask=(U(1)<<bits)-1;
        for (int ticks=1;ticks<=max_steps;ticks++) {
            // The leftmost cell occupies the low field. Checking the width up
            // front keeps every shift bits*i strictly below 64.
            const int offset=bits*i;
            auto r=table[symbols*q+int((a>>offset)&mask)];
            if(r.next==Hole && stop) return e.jump={Hole,d,ticks-1,a};
            a=(a & ~(mask<<offset)) | U(r.write)<<offset;
            q=r.next; i+=r.move;
            if (i<0 || i>=w || q<0) return e.jump={q,i<0,ticks,a};
        }
        return e.jump={Budget,0,0,0};
    }
};

struct Run { U a,n; };
struct Seen {
    int epoch, q, d, j, l, r;
    T time;
    Run runs[40];
};
struct Guard { U n; int mode; };
static Seen history[4096];
static Guard guards[4096];
struct Event { int j, span; U total; };
struct Attempt {
    vector<Run> side[2];
    T clock=0;
    int barrier=0;
    vector<Event> events;
    int q,d=0,j=0;
    int peak=0;
    explicit Attempt(int start) : q(start) {}
    bool step(const Program& p, int w, Guard& guard) {
        auto& src=side[d];
        const auto x=src.empty()?Run{0,1}:src.back();
        auto z=p.cross(q,d,x.a,w);
        bool whole=q==z.q && d==z.d;
        if (z.q==Budget || (whole && src.empty())) return false;
        guard={x.n,src.empty()?0:whole?1:x.n==1?2:3};
        const auto n=whole?x.n:1;
        if (!src.empty() && !(src.back().n-=n)) src.pop_back();
        auto& dest=side[1-z.d];
        if (!dest.empty() && dest.back().a==z.word) dest.back().n+=n;
        else if (!dest.empty() || z.word) dest.push_back({z.word,n});
        clock+=T(n)*z.cost; ++j;
        q=z.q; d=z.d;
        peak=max(peak,int(side[0].size()+side[1].size()));
        return peak<=max_runs && clock<ceiling && (dest.empty() || dest.back().n<=cap);
    }
    // A repeated layout suggests a loop. Try one more copy and compare
    // the changes in run lengths and the branches taken before proposing
    // a finite number of repetitions.
    bool revisit(const Program& p,int w,size_t max_events) {
        int l=int(side[0].size()), r=int(side[1].size());
        if (l+r>40) return true;
        U key=(U(q)*2+d+1)*101+l;
        for (const auto& a:side) for(auto x:a)
            key=(key^x.a)*0x9e3779b97f4a7c15ULL+(x.n==1);
        auto& v=history[key>>52];
        int span=j-v.j;
        T previous=v.time;
        bool fit=v.epoch==serial && v.q==q && v.d==d && v.l==l && v.r==r
                 && v.j>=barrier && span>0 && span<=4096;
        v.epoch=serial;v.q=q;v.d=d;v.l=l;v.r=r;v.j=j;v.time=clock;
        if (!fit) {
            // No prior layout to compare. Save only the two live run ranges.
            auto middle=copy(side[0].begin(),side[0].end(),v.runs);
            copy(side[1].begin(),side[1].end(),middle);
            return true;
        }
        int64_t delta[40];
        int i=0;
        for (auto& a:side) for (auto x:a) {
            if (fit && v.runs[i].a!=x.a) fit=false;
            delta[i]=int64_t(x.n)-int64_t(v.runs[i].n);
            v.runs[i++]=x;
        }
        if (!fit) return true;
        Attempt b(q);
        b.side[0]=side[0]; b.side[1]=side[1]; b.d=d;
        U extra=cap;
        for(int k=0;k<span;k++) {
            Guard past=guards[(j-span+k)&4095], next;
            if (!b.step(p,w,next) || past.mode!=next.mode) return true;
            if (next.n<past.n) {
                extra=min(extra,(past.n-(past.mode==3?2:1))/(past.n-next.n));
                if (extra<2) return true;
            }
        }
        if (b.d!=d || b.q!=q) return true;
        i=0;
        for(int s=0;s<2;s++) {
            if (b.side[s].size()!=side[s].size()) return true;
            for(size_t k=0;k<side[s].size();k++) {
                auto now=side[s][k],end=b.side[s][k];
                if(end.a!=now.a || T(now.n)+delta[i++]!=end.n) return true;
            }
        }
        if (extra==cap) return false; // No shrinking guard gave a finite bound.
        i=0;
        for (auto& a:side) for(auto x:a) {
            T n=x.n+T(extra)*delta[i++];
            if(n<=0 || n>cap) return true;
        }
        T first=clock-previous;
        T last=first+(b.clock-first)*extra;
        if(last<=0 || last>T(cap)*span*max_steps) return true;
        T more=(b.clock+last)*extra/2;
        if (clock+more>=ceiling || events.size()>=max_events) return false;
        clock+=more;
        i=0;
        for (auto& a:side) for(auto& x:a) x.n=U(x.n+T(extra)*delta[i++]);
        events.push_back({j-span,span,1+extra}); // The layout saved at j belongs to the pre-jump tape.
        barrier=j+1;
        return true;
    }
    void counts(int bits) const {
        T ones=0, population=0;
        for(auto& s:side) for(auto x:s) {
            if(bits==1) ones+=T(x.n)*__builtin_popcountll(x.a);
            else for(U word=x.a;word;word>>=bits) {
                U digit=word&((1u<<bits)-1);
                if(digit==1) ones+=x.n;
                if(digit!=0) population+=x.n;
            }
        }
        cout<<" "<<decimal(ones);
        if(bits!=1) cout<<" "<<decimal(population);
    }
};

int main(int argc,char**argv) {
    ios::sync_with_stdio(false);
    if (argc<3) return 1;
    int budget=number(argv[1]);
    insist(budget>0 && budget<=8000000);
    const bool extended=string(argv[2])=="--extended";
    const size_t max_events=extended ? 262144 : 100000;
    vector<int> widths;
    int first=extended?3:2;
    bool stop=first<argc && string(argv[first])=="--stop";
    for(int i=first+int(stop);i<argc;i++) {
        int w=number(argv[i]);
        insist(1<=w && w<=64);
        widths.push_back(w);
    }
    if (widths.empty()) return 1;
    const int narrow=*min_element(widths.begin(),widths.end());
    string code,start;
    while(cin>>code>>start) {
        auto begin=Clock::now();
        try {
            Program p(code,start,stop);
            for(int w:widths) insist(w<=64/p.bits);
            T best=0;
            vector<Event> path;
            int peak=0,attempts=0,bj=0,be=0;
            bool done=false;
            int best_width=0;
            auto attempt=[&](int w,int fuel) {
                ++serial; ++attempts;
                Attempt a(p.start);
                while(a.q>=0 && a.j<fuel && a.revisit(p,w,max_events) && a.step(p,w,guards[a.j&4095])) {}
                if (a.clock>best) { best_width=w;best=a.clock; peak=a.peak;bj=a.j;be=int(a.events.size()); }
                if (a.q==Halt || a.q==Hole) {
                    cout<<(a.q==Halt?"explicit":stop?"undefined":"normalized")
                        <<" "<<w<<" "<<a.j<<" "<<decimal(a.clock);
                    a.counts(p.bits);
                    path=std::move(a.events);
                    done=true;
                }
            };
            int test=min(16384,budget);
            for(int w:widths) {
                attempt(w,test);
                if(done)break;
            }
            // The width that went farthest on a short prefix can fall behind later.
            const int leader=best_width;
            if(!done && leader && budget>test) attempt(leader,budget);
            if(!done && extended && leader!=narrow && budget>test) attempt(narrow,budget);
            if(!done) cout<<"unresolved 0 "<<bj<<" 0 "<<be;
            cout<<" "<<attempts<<" "<<decimal(best)<<" "<<peak;
            for(auto e:path) cout<<" "<<e.j<<","<<e.span<<","<<e.total;
        } catch (exception&) { cout<<"invalid 0 0 0 0 0 0 0"; }
        cout<<" "<<chrono::duration_cast<chrono::microseconds>(Clock::now()-begin).count()<<endl;
    }
}

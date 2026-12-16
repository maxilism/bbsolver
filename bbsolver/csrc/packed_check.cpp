// Check one receipt per line against a compact machine, start state and
// missing-slot policy. Replay begins on blank tape with no scanner history.
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef __SIZEOF_INT128__
#error "The packed engine needs compiler support for 128-bit integers"
#endif

using namespace std;
using Wide = __int128;
using Word = uint64_t;
const Wide max_total=Wide(1)<<120;
const int64_t max_n=int64_t(1)<<45;
static void require(bool good) {
    if(!good) throw invalid_argument("rejected");
}
static Wide nat(const string& s,Wide high) {
    require(!s.empty() && (s.size()==1 || s[0]!='0'));
    Wide x=0;
    for(char c:s) {
        require('0'<=c && c<='9');
        x=x*10+(c-'0');
        require(x<=high);
    }
    return x;
}
static int state(const string& label) {
    if(label.size()==1) {
        char c=label.front();
        if(c>='A'&&c<='Y') return c-'A';
        if(c>='a'&&c<='z') return c-'a'+25;
    }
    require(label.size()>=4 && label.back()==']' && label.front()=='[');
    int n=int(nat(label.substr(1,label.size()-2),999999999));
    require(n>=51);
    return n;
}

struct Action { int to, step, write; };
const int EXPLICIT=-1, NORMALIZED=-2, UNDEFINED=-3;
static vector<vector<Action>> parse(const string& code,const string& policy) {
    require(policy=="1RZ" || policy=="stop");
    require(!code.empty() && code.size()<=65536 && code.back()!='_');
    vector<vector<Action>> rules;
    istringstream input(code);
    string row;
    while(getline(input,row,'_')) {
        vector<Action> actions;
        while(!row.empty()) {
            require(actions.size()<10);
            if(row.substr(0,3)=="---") {
                actions.push_back({policy=="1RZ"?NORMALIZED:UNDEFINED,1,1});
                row.erase(0,3);
            } else {
                require(row.size()>=3 && row[0]>='0' && row[0]<='9' && (row[1]=='L'||row[1]=='R'));
                auto end=row[2]=='['?row.find(']'):2;
                require(end!=string::npos);
                actions.push_back({row[2]=='Z'?EXPLICIT:state(row.substr(2,end-1)),
                                   row[1]=='L'?-1:1,row[0]-'0'});
                row.erase(0,end+1);
            }
        }
        require(actions.size()>=2 && (rules.empty() || actions.size()==rules[0].size()));
        rules.push_back(std::move(actions));
    }
    for(auto& row:rules) for(auto x:row)
        require(x.to<int(rules.size()) && x.write<int(row.size()));
    return rules;
}

// Store the leftmost cell in the high field. Side 1 means entry into
// the right half. A terminal read may occur anywhere inside a word.
struct Result { Word word; int q,side,ticks; };
struct Key { Word word; int q,side; };
struct Slot { Key key; Result result; };
struct Tape {
    struct Run { Word word; int64_t n; };
    int q,side=1;
    vector<Run> half[2];
    void counts(int width,int pitch,Wide ones,Wide population) const {
        for(auto& v:half) for(auto& r:v) {
            if(pitch==1) {
                ones-=Wide(r.n)*__builtin_popcountll(r.word);
                continue;
            }
            for(int j=0;j<width;j++) {
                int digit=int((r.word>>(j*pitch))&((1<<pitch)-1));
                if(digit==1) ones-=r.n;
                if(digit) population-=r.n;
            }
        }
        require(ones==0 && population==0);
    }
};
struct Checker {
    vector<vector<Action>> rules;
    int width,pitch;
    vector<Slot> cache;
    int64_t work=100000000;
    Checker(const string& code,const string& convention,int w,bool multi):
        rules(parse(code,convention)),width(w),cache(65536) {
        int m=int(rules.at(0).size());
        require((m>2)==multi);
        pitch=m==2?1:m<=4?2:m<=8?3:4;
        require(width>0 && width<=64/pitch);
    }
    Result cross(int q,int d,Word word) {
        Word h=word*0xd6e8feb86659fd93ULL + Word(2*q+d)*0x517cc1b727220a95ULL;
        auto& bucket=cache[(h>>48) ^ ((h>>17)&65535)];
        auto k=bucket.key;
        if(bucket.result.ticks && k.word==word && k.q==q && k.side==d)
            return bucket.result;
        bucket.key={word,q,d};
        int head=d?0:width-1;
        for(int j=1;j<=200000;j++) {
            require(--work>=0);
            const int offset=pitch*(width-1-head);
            const int digit=int((word>>offset)&((1<<pitch)-1));
            Action a=rules[q].at(digit);
            if(a.to==UNDEFINED) return bucket.result={word,UNDEFINED,d,j-1};
            word ^= Word(digit^a.write)<<offset;
            head+=a.step;
            q=a.to;
            if(q<0 || head<0 || head==width) return bucket.result={word,q,head==width,j};
        }
        throw invalid_argument("crossing cap");
    }
    // A crossing that preserves the state and direction repeats on every
    // identical word ahead. For a single crossing the only test on a run
    // length is whether removing one word empties the run.
    Wide advance(Tape& x,int length,vector<int>* guards=nullptr,bool match=false) {
        Wide clock=0;
        for(int j=0;j<length;j++) {
            require(x.q>=0);
            auto& src=x.half[x.side];
            Result r=cross(x.q,x.side,src.empty()?0:src.back().word);
            bool bulk=r.q==x.q && r.side==x.side;
            require(!src.empty() || !bulk);
            int64_t n=bulk?src.back().n:1;
            if(guards) {
                int branch=src.empty()?0:bulk?1:src.back().n==1?2:3;
                if(match) require((*guards)[j]==branch);
                else guards->push_back(branch);
            }
            if(!src.empty()) {
                src.back().n-=n;
                if(!src.back().n) src.pop_back();
            }
            auto& dst=x.half[1-r.side];
            if(!dst.empty() && dst.back().word==r.word) {
                dst.back().n+=n;
                require(dst.back().n<=max_n);
            } else if(r.word || !dst.empty()) {
                require(dst.size()<131072);
                dst.push_back({r.word,n});
            }
            x.side=r.side; x.q=r.q;
            clock+=Wide(n)*r.ticks;
        }
        return clock;
    }

    // Replay the first and last iterations with the same branch choices.
    // Along that path every count is affine, so a guard true at both ends
    // holds throughout. Check that words and control return unchanged and
    // the net change in each count agrees. The costs then sum as an
    // arithmetic progression.
    Wide repeated(Tape& x,int length,int64_t n) {
        require(n>=2 && x.half[0].size()+x.half[1].size()<=40);
        auto first=x;
        vector<int> branch;
        Wide a=advance(x,length,&branch);
        require(x.q==first.q && x.side==first.side);
        auto last=first;
        for(int i:{0,1}) {
            auto& v=last.half[i]; auto& w=x.half[i];
            require(v.size()==w.size());
            for(size_t k=0;k<v.size();k++) {
                require(v[k].word==w[k].word);
                Wide m=v[k].n+Wide(n-1)*(w[k].n-v[k].n);
                require(m>=1 && m<=max_n);
                v[k].n=int64_t(m);
            }
        }
        Wide b=advance(last,length,&branch,true);
        require(x.q==last.q && x.side==last.side);
        for(int i:{0,1}) {
            auto& v=last.half[i]; auto& u=first.half[i]; auto& w=x.half[i];
            require(v.size()==w.size());
            for(size_t k=0;k<v.size();k++) {
                require(v[k].word==w[k].word);
                require(v[k].n==u[k].n+Wide(n)*(w[k].n-u[k].n));
            }
        }
        x=std::move(last);
        Wide twice=(a+b)*n;
        require(twice%2==0);
        return twice/2;
    }
    bool verify(istringstream& in,int start,const string& kind,int actions,
                Wide clock,Wide ones,Wide population) {
        require(start<int(rules.size()));
        Tape x;
        x.q=start;
        string event;
        int done=0, count=0;
        Wide time=0;
        while(in>>event) {
            // Accept both search profiles under the same byte and interpreter limits.
            require(++count<=262144);
            size_t i=event.find(','),j=event.rfind(',');
            require(i<j);
            int at=int(nat(event.substr(0,i),actions));
            int len=int(nat(event.substr(i+1,j-i-1),4096));
            int64_t n=int64_t(nat(event.substr(j+1),max_n));
            require(len>0 && at>=done && at+len<=actions);
            time+=advance(x,at-done);
            time+=repeated(x,len,n);
            require(time<max_total);
            done=at+len;
        }
        time+=advance(x,actions-done);
        require(time==clock);
        x.counts(width,pitch,ones,population);
        return (x.q==EXPLICIT && kind=="explicit")
            || (x.q==NORMALIZED && kind=="normalized")
            || (x.q==UNDEFINED && kind=="undefined");
    }
};

static bool verify(const string& record) {
    try {
        require(record.size()<=8*1024*1024);
        istringstream line(record);
        string table,start,policy,kind,w,n,t,p,nonblank;
        require(bool(line>>table));
        // Legacy binary worker requests start directly with the table.
        bool multi=table=="BBPACK2";
        if(multi) {
            require(record.size()<8*1024*1024 && record.front()!=' ' && record.back()!=' ');
            require(record.find("  ")==string::npos);
            for(unsigned char c:record) require(c>=32 && c<=126);
            require(bool(line>>table));
        }
        require(bool(line>>start>>policy>>kind>>w>>n>>t>>p));
        if(multi) require(bool(line>>nonblank));
        int width=int(nat(w,64)),actions=int(nat(n,8000000));
        require(width>0 && actions>0);
        return Checker(table,policy,width,multi).verify(line,state(start),kind,actions,
                   nat(t,max_total-1),nat(p,max_total-1),multi?nat(nonblank,max_total-1):0);
    } catch(const exception&) { return false; }
}

int main() {
    ios::sync_with_stdio(false);
    string line;
    while(getline(cin,line)) cout<<(verify(line)?"ACCEPT":"REJECT")<<endl;
}

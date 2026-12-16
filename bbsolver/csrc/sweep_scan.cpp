// Try widths with each side packed nearest bit first. The verifier in
// sweep_check.cpp derives its own crossing rules and final observation.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Count = std::int64_t;
constexpr Count max_clock = Count(1) << 60;
constexpr int hole = -2, halt = -1, strip_limit = 2000000;

struct Move {
    int bit = 0, dir = 0, state = hole;
};
struct Jump {
    int cost = 0, out = 0, delta = 0;
};

int weight(int bits) {
    int ones = 0;
    for (; bits; bits >>= 1) ones += bits & 1;
    return ones;
}

struct Program {
    Move cmd[16];
    int states, start;

    Program(const std::string& s, char initial) {
        if (s.empty() || s.size() > 55 || (s.size()+1)%7) throw std::invalid_argument("table");
        states = int((s.size()+1)/7);
        auto state = [&](char c) {
            if (c < 'A' || c >= 'A'+states) throw std::invalid_argument("state");
            return c-'A';
        };
        start = state(initial);
        for (int i = 0; i < 2*states; ++i) {
            int j = 3*i + i/2;
            if (i && i%2 == 0 && s[j-1] != '_') throw std::invalid_argument("row");
            if (s.compare(j, 3, "---") == 0) continue;
            if ((s[j] != '0' && s[j] != '1') || (s[j+1] != 'R' && s[j+1] != 'L'))
                throw std::invalid_argument("move");
            cmd[i] = {s[j]-'0', s[j+1] == 'R' ? 1 : -1, s[j+2] == 'Z' ? halt : state(s[j+2])};
        }
    }

    // Read p as the next w bits in the direction of the first move.
    // A periodic continuation needs its last bit to match the scanned bit.
    Jump cross(int slot, int p, int w) const {
        const int d = cmd[slot].dir;
        if (!d || (p >> (w-1)) != (slot & 1)) return {};
        const int input = ((p << 1) & ((1 << w)-1)) | (slot & 1);
        int bits = input, q = slot/2, i = 0;
        for (int ticks = 1; ticks <= 128; ++ticks) {
            auto m = cmd[2*q + ((bits >> i) & 1)];
            if (m.state < 0) return {};
            bits = (bits & ~(1 << i)) | (m.bit << i);
            q = m.state;
            i += m.dir*d;
            if (i < 0) return {};
            if (i == w) {
                if (q != slot/2) return {};
                int out = 0;
                for (int j = 0; j < w; ++j) out = 2*out + ((bits >> j) & 1);
                return {ticks, out, weight(bits)-weight(input)};
            }
        }
        return {};
    }
};

struct Strip {
    Count length;
    int pattern;
};
struct Side {
    std::vector<Strip> strips;
    int w, mask;
    explicit Side(int width) : w(width), mask((1 << width)-1) {}

    int pop() {
        if (strips.empty()) return 0;
        auto& s = strips.back();
        int b = s.pattern & 1;
        s.pattern = (s.pattern >> 1) | (b << (w-1));
        if (!--s.length) strips.pop_back();
        return b;
    }

    void push(int b) {
        if (!strips.empty()) {
            auto& s = strips.back();
            if (s.length < w || (s.pattern >> (w-1)) == b) {
                s.pattern = ((s.pattern << 1) & mask) | b;
                ++s.length;
                return;
            }
        }
        if (b || !strips.empty()) strips.push_back({1,b});
    }

    // n is a multiple of w. Only the low length bits matter on a short strip.
    void prepend(Count n, int p) {
        if (!strips.empty()) {
            auto& s = strips.back();
            if (s.pattern == p || (s.length < w && !((s.pattern^p) & ((1 << s.length)-1)))) {
                s.pattern = p;
                s.length += n;
                return;
            }
        }
        if (p || !strips.empty()) strips.push_back({n,p});
    }
};

struct Result {
    Count time = 0, head = 0, ones = 0;
    int width = 0, slot = -1;
    const char* kind = "unknown";
};

Result simulate(const Program& p, bool fill, int w, Count budget) {
    Side left(w), right(w);
    std::vector<Jump> jumps((2*p.states) << w);
    for (int slot = 0; slot < 2*p.states; ++slot)
        for (int x = 0; x < (1 << w); ++x)
            jumps[(slot << w) | x] = p.cross(slot,x,w);

    int b = 0, q = p.start;
    Result result;
    result.width = w;
    for (Count i = 0; i < budget && result.time < max_clock; ++i) {
        const int slot = 2*q+b;
        auto move = p.cmd[slot];
        if (move.state < 0) {
            result.slot = slot;
            if (move.state == hole && !fill) {
                result.kind = "undefined";
                break;
            }
            result.kind = move.state == hole ? "normalized" : "explicit";
            if (move.state == hole) move = {1,1,halt};
            result.ones += move.bit-b;
            result.head += move.dir;
            ++result.time;
            break;
        }
        if (left.strips.size()+right.strips.size() >= strip_limit) break;
        Side& from = move.dir == 1 ? right : left;
        Side& to = move.dir == 1 ? left : right;
        if (!from.strips.empty() && from.strips.back().length >= w) {
            auto& top = from.strips.back();
            auto jump = jumps[(slot << w) | top.pattern];
            if (jump.cost) {
                const Count copies = top.length/w;
                if (copies > (max_clock-result.time)/jump.cost) break;
                const Count n = copies*w;
                top.length -= n;
                if (!top.length) from.strips.pop_back();
                to.prepend(n,jump.out);
                result.head += move.dir*n;
                result.ones += copies*jump.delta;
                result.time += copies*jump.cost;
                continue;
            }
        }
        to.push(move.bit);
        result.ones += move.bit-b;
        result.head += move.dir;
        b = from.pop();
        q = move.state;
        ++result.time;
    }
    return result;
}
} // namespace

int main() {
    std::string code, policy;
    char start;
    Count budget;
    if (!(std::cin >> code >> start >> policy >> budget) || budget < 1 || budget > (Count(1) << 34)
            || (policy != "stop" && policy != "1RZ")) return 2;
    try {
        Program p(code,start);
        const Count probe = std::min<Count>(4096,budget);
        Result best;
        int w;
        while (std::cin >> w) {
            if (w < 1 || w > 8) return 2;
            auto trial = simulate(p,policy=="1RZ",w,probe);
            if (!best.width || trial.time > best.time || trial.slot >= 0) best = trial;
            if (trial.slot >= 0) break;
        }
        if (!best.width) return 2;
        if (best.slot < 0 && probe < budget) best = simulate(p,policy=="1RZ",best.width,budget);
        if (best.slot < 0) std::cout << "unknown\n";
        else std::cout << best.width << ' ' << best.kind << ' ' << char('A'+best.slot/2)
                       << best.slot%2 << ' ' << best.time << ' ' << best.ones << ' ' << best.head << '\n';
    } catch (const std::exception&) {
        return 2;
    }
}

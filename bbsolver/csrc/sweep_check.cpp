// Replay from the machine, start, policy, budget and width alone.
// Each chunk indexes its bits by absolute position modulo the width,
// with phase zero at the origin.
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Count = std::int64_t;
constexpr Count clock_limit = Count(1) << 60;
constexpr int missing = 8, stopped = 9;

void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid replay");
}

struct Chunk {
    Count cells;
    int mask, bits;
};
struct Side {
    std::vector<Chunk> chunks;

    void add(Count n, int mask, int bits) {
        if (!chunks.empty()) {
            auto& a = chunks.back();
            if (!((a.bits ^ bits) & a.mask & mask)) {
                a.cells += n;
                a.mask |= mask;
                a.bits |= bits;
                return;
            }
        }
        chunks.push_back({n,mask,bits});
    }

    // After a drop the mask can still constrain a phase that no longer
    // occurs. This may prevent a later merge, but the length still keeps
    // every read inside the chunk.
    void drop(Count n) {
        require(!chunks.empty() && chunks.back().cells >= n);
        chunks.back().cells -= n;
        if (!chunks.back().cells) chunks.pop_back();
    }

    int take(int phase) {
        if (chunks.empty()) return 0;
        require(chunks.back().mask & (1 << phase));
        int bit = (chunks.back().bits >> phase) & 1;
        drop(1);
        return bit;
    }

    Count marks(Count head, int sign, int width) const {
        Count total = 0;
        for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
            if (it->cells >= width) {
                require(it->mask == (1 << width)-1);
                int weight = 0;
                for (int b = it->bits; b; b >>= 1) weight += b & 1;
                total += it->cells/width * weight;
            }
            for (int i = 1; i <= it->cells % width; ++i) {
                int phase = int(((head + sign*i) % width + width) % width);
                require(it->mask & (1 << phase));
                total += (it->bits >> phase) & 1;
            }
            head += sign*it->cells;
        }
        return total;
    }
};

struct Instruction {
    int state = missing, write = 0, sign = 0;
};
struct Crossing {
    int ticks = 0, content = 0;
};
struct Replay {
    Instruction table[8][2];
    Crossing rules[8][8][256];
    int width, first;

    Replay(const std::string& code, char start, int w) : width(w), first(start-'A') {
        require(w >= 1 && w <= 8 && !code.empty() && code.back() != '_');
        std::istringstream input(code);
        std::string row;
        int states = 0;
        while (std::getline(input,row,'_')) {
            require(states < 8 && row.size() == 6);
            for (int bit = 0; bit < 2; ++bit) {
                auto cmd = row.substr(3*bit,3);
                if (cmd == "---") continue;
                require(cmd[0] == '0' || cmd[0] == '1');
                require(cmd[1] == 'L' || cmd[1] == 'R');
                require((cmd[2] >= 'A' && cmd[2] <= 'H') || cmd[2] == 'Z');
                table[states][bit] = {cmd[2] == 'Z' ? stopped : cmd[2]-'A',
                                      cmd[0]-'0', cmd[1] == 'L' ? -1 : 1};
            }
            ++states;
        }
        require(first >= 0 && first < states);
        for (int q = 0; q < states; ++q)
            for (auto r : table[q]) require(r.state < states || r.state >= missing);
        for (int q = 0; q < states; ++q)
            for (int phase = 0; phase < width; ++phase)
                for (int a = 0; a < (1 << width); ++a)
                    rules[q][phase][a] = prove(q,phase,a);
    }

    Crossing prove(int state, int phase, int word) const {
        // A reusable crossing must exit the far end in its entry state
        // without reading outside this left-to-right array of literal cells.
        auto step = table[state][(word >> phase) & 1];
        if (step.state >= missing) return {};
        int d = step.sign, i = d == 1 ? 0 : width-1;
        const int origin = phase + width - i;
        int tape[8];
        for (int j = 0; j < width; ++j) tape[j] = (word >> ((origin+j) % width)) & 1;
        int q = state;
        for (int cost = 1; cost <= 256; ++cost) {
            auto r = table[q][tape[i]];
            if (r.state >= missing) return {};
            tape[i] = r.write;
            q = r.state;
            i += r.sign;
            if (i < 0 || i == width) {
                if (i != (d == 1 ? width : -1) || q != state) return {};
                int out = 0;
                for (int j = 0; j < width; ++j) out |= tape[j] << ((origin+j) % width);
                return {cost,out};
            }
        }
        return {};
    }

    void run(Count budget, bool fill) const {
        Side sides[2];
        int q = first, b = 0, phase = 0;
        Count t = 0, h = 0;
        for (Count j = 0; j < budget && t < clock_limit; ++j) {
            auto r = table[q][b];
            if (r.state >= missing) {
                Count ones = b + sides[0].marks(h,-1,width) + sides[1].marks(h,1,width);
                const char* kind = "undefined";
                if (r.state == stopped) {
                    kind = "explicit";
                    h += r.sign;
                    ones += r.write-b;
                    ++t;
                } else if (fill) {
                    kind = "normalized";
                    ++h;
                    ones += 1-b;
                    ++t;
                }
                std::cout << width << ' ' << kind << ' ' << char(q+'A') << b << ' '
                          << t << ' ' << ones << ' ' << h << '\n';
                return;
            }
            auto& src = sides[r.sign > 0];
            auto& dst = sides[r.sign < 0];
            if (src.chunks.size()+dst.chunks.size() >= 2000000) break;
            if (!src.chunks.empty()) {
                const auto a = src.chunks.back();
                if (a.cells >= width && ((a.bits >> phase) & 1) == b) {
                    require(a.mask == (1 << width)-1);
                    const auto jump = rules[q][phase][a.bits];
                    if (jump.ticks) {
                        // The scanned cell already supplies the first bit,
                        // so take span-1 cells from the source. The next
                        // read can belong to a different chunk.
                        Count copies = (a.cells+1)/width;
                        if (copies > (clock_limit-t)/jump.ticks) break;
                        Count span = width*copies;
                        src.drop(span-1);
                        b = src.take(phase);
                        dst.add(span,(1 << width)-1,jump.content);
                        t += copies*jump.ticks;
                        h += span*r.sign;
                        continue;
                    }
                }
            }
            ++t;
            h += r.sign;
            dst.add(1,1 << phase,r.write << phase);
            phase += r.sign;
            if (phase == width) phase = 0;
            else if (phase < 0) phase = width-1;
            b = src.take(phase);
            q = r.state;
        }
        std::cout << "unknown\n";
    }
};
} // namespace

int main() {
    std::string code, policy, extra;
    char start;
    Count budget;
    int width;
    if (!(std::cin >> code >> start >> policy >> budget >> width) || (std::cin >> extra)) return 2;
    if (budget < 1 || budget > (Count(1) << 34) || (policy != "stop" && policy != "1RZ")) return 2;
    try {
        Replay(code,start,width).run(budget,policy == "1RZ");
    } catch (const std::exception&) {
        return 2;
    }
}

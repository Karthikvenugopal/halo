// Compact grammar for deterministic priority BPE. Only the dictionary is compiled.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ranked_text {
using Byte = uint8_t;
using Id = uint32_t;
constexpr Id missing = UINT32_MAX;
enum Family : Id { gemma, qwen, tekken, o200k };
enum Flags : Byte { upper = 1, lower = 2, letter = 4, number = 8, space = 16, folded_s = 32, check_nfc = 64 };

inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid grammar or input");
}

struct Reader {
    const Byte* cursor;
    const Byte* end;

    Id read() {
        require(end - cursor >= 4);
        Id i;
        std::memcpy(&i, cursor, 4);
        cursor += 4;
        return i;
    }
    std::string text() {
        const Id n = read();
        require(n && n <= 4096 && end - cursor >= n);
        std::string s(reinterpret_cast<const char*>(cursor), n);
        cursor += n;
        return s;
    }
};

struct Join { Id left, right, result; };

struct ShortWord {
    uint64_t data = 0;
    Id id = missing;
    Id size = 0;
};
struct LongWord {
    uint64_t first = 0, last = 0;
    Id id = missing, size = 0;
};

inline uint64_t long_hash(uint64_t first, uint64_t last) {
    return first ^ (last * UINT64_C(0xd6e8feb86659fd93));
}

// Small values are copied with their length. Zero bytes are ordinary text.
inline uint64_t word_key(const Byte* p, unsigned n) {
    uint64_t key = 0;
    if (n == 8) std::memcpy(&key, p, 8);
    else if (n >= 4) {
        uint32_t a, b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, p + n - 4, 4);
        key = a | (uint64_t(b) << ((n - 4) * 8));
    } else if (n >= 2) {
        uint16_t a;
        std::memcpy(&a, p, 2);
        key = a | (uint64_t(p[n - 1]) << ((n - 1) * 8));
    } else if (n == 1) key = *p;
    return key;
}

inline size_t index_for(uint64_t x, int bits) {
    return ((x ^ (x >> 32)) * UINT64_C(0x9e3779b185ebca87)) >> (64 - bits);
}

struct Grammar {
    Family family;
    Id vocab, eos;
    std::array<Id, 256> bytes;
    std::vector<Id> scalar;
    std::vector<Byte> classes;
    std::vector<Join> joins;
    std::vector<uint64_t> slots;
    std::vector<ShortWord> words;
    std::vector<LongWord> longer;
    std::array<std::array<Byte, 256>, 256> adjacent{};
    std::array<Id, 256> ascii;
    std::unordered_map<std::string, Id> direct;
    std::array<bool, 256> direct_lead{};
    std::vector<std::array<Id, 128>> extra{1};
    std::vector<Id> terminal{missing};
    int pair_bits = 0;
    static constexpr int word_bits = 18;

    explicit Grammar(Reader r) {
        require(r.read() == 0x31475042);
        const Id kind = r.read();
        require(kind <= o200k);
        family = Family(kind);
        vocab = r.read();
        eos = r.read();
        const Id singles = r.read(), runs = r.read(), count = r.read(), specials = r.read();
        require(vocab && vocab < (1u << 20) && eos < vocab && singles <= vocab && runs <= 0x110000 &&
                count <= vocab && specials <= 8192);
        for (auto& id : bytes) { id = r.read(); require(id < vocab); }
        if (family == gemma) scalar.assign(0x110000, missing);
        else classes.resize(0x110000);
        for (Id i = 0; i < singles; ++i) {
            Id cp = r.read(), id = r.read();
            require(cp < scalar.size() && id < vocab);
            scalar[cp] = id;
        }
        if (family == gemma) {
            require(scalar[0x2581] != missing);
            scalar[32] = scalar[0x2581];
            std::copy_n(scalar.begin(), 128, ascii.begin());
            std::fill(ascii.begin() + 128, ascii.end(), missing);
        } else ascii = bytes;
        Id cursor = 0;
        Byte last = 0;
        for (Id i = 0; i < runs; ++i) {
            Id start = r.read(), value = r.read();
            require(start >= cursor && start < classes.size() && value < 128);
            std::fill(classes.begin() + cursor, classes.begin() + start, last);
            cursor = start;
            last = Byte(value);
        }
        if (!classes.empty()) std::fill(classes.begin() + cursor, classes.end(), last);
        while ((1u << pair_bits) < 2 * count + 1) ++pair_bits;
        require(pair_bits && pair_bits <= 22);
        slots.assign(size_t(1) << pair_bits, 0);
        joins.reserve(count);
        std::vector<Id> producer(vocab, missing);
        for (Id i = 0; i < count; ++i) {
            Id a = r.read(), b = r.read(), c = r.read();
            require(a < vocab && b < vocab && c < vocab && producer[c] == missing);
            producer[c] = i;
            joins.push_back({a,b,c});
            const uint64_t key = (uint64_t(a) << 20) | b;
            size_t pos = index_for(key, pair_bits);
            while (slots[pos]) pos = (pos + 1) & (slots.size() - 1);
            slots[pos] = (key << 24) | (i + 1);
        }
        for (Id i = 0; i < specials; ++i) {
            Id id = r.read(), state = 0;
            require(id < vocab);
            for (Byte c : r.text()) {
                require(c < 128);
                if (!extra[state][c]) {
                    extra[state][c] = Id(extra.size());
                    extra.emplace_back();
                    terminal.push_back(missing);
                }
                state = extra[state][c];
            }
            terminal[state] = id;
        }
        const Id unmerged = r.read();
        require(unmerged <= vocab);
        for (Id i = 0; i < unmerged; ++i) {
            Id id = r.read();
            auto s = r.text();
            require(id < vocab && (family == tekken || family == o200k));
            direct_lead[Byte(s.front())] = true;
            direct.emplace(std::move(s),id);
        }
        require(r.cursor == r.end);
        build_frontier(producer);
        if (family == gemma) verify_cuts();
    }

    void verify_cuts() const {
        auto alpha = [](unsigned c) { return (c|32u)-'a' < 26u; };
        auto other = [alpha](unsigned c) { return c != ' ' && c-'0' >= 10u && !alpha(c); };
        for (unsigned a = 0; a < 128; ++a) {
            for (unsigned b = 0; b < 128; ++b) {
                if (!adjacent[a][b]) continue;
                require((alpha(b) && (alpha(a) || a == ' ')) ||
                        (other(b) && (other(a) || a == ' ')) ||
                        (b == ' ' && (a == '>' || a == ' ')));
            }
        }
    }

    // Reconstruct the first and last input symbols, and up to sixteen bytes of spelling,
    // from the binary derivation. Priorities need not be topologically sorted.
    struct Span {
        uint64_t key = 0, high = 0;
        uint16_t first = 256, last = 256;
        Byte size = 0;
    };

    Span derive(Id id, std::vector<Span>& spans, const std::vector<Id>& producer, int depth) {
        Span& span = spans[id];
        if (span.size) return span;
        require(depth < 256 && producer[id] != missing);
        const auto& join = joins[producer[id]];
        const Span l = derive(join.left, spans, producer, depth + 1);
        const Span r = derive(join.right, spans, producer, depth + 1);
        span.size = Byte(std::min(17, int(l.size) + r.size));
        span.first = l.first;
        span.last = r.last;
        if (span.size <= 16) {
            using Word = unsigned __int128;
            const Word a = (Word(l.high) << 64) | l.key;
            const Word b = (Word(r.high) << 64) | r.key;
            const Word result = a | (b << (8*l.size));
            span.key = uint64_t(result);
            span.high = uint64_t(result >> 64);
        }
        if (l.last < 256 && r.first < 256) adjacent[l.last][r.first] = 1;
        return span;
    }

    void build_frontier(const std::vector<Id>& producer) {
        std::vector<Span> spans(vocab);
        if (family == gemma) {
            for (Id i = 128; i < scalar.size(); ++i) {
                if (scalar[i] != missing) spans[scalar[i]].size = 17;
            }
        }
        for (unsigned i = 0; i < 256; ++i) {
            if (ascii[i] != missing) spans[ascii[i]] = {i, 0, uint16_t(i), uint16_t(i), 1};
        }
        words.resize(1u << word_bits);
        longer.resize(1u << 17);
        for (const auto& join : joins) {
            const auto s = derive(join.result, spans, producer, 0);
            if (s.size > 16) continue;
            if (s.size <= 8) {
                size_t k = index_for(s.key, word_bits);
                for (unsigned i=0;i<4;++i,k=(k+1)&(words.size()-1)) {
                    if (!words[k].size) { words[k]={s.key,join.result,s.size}; break; }
                }
            } else {
                const uint64_t tail = uint64_t(((static_cast<unsigned __int128>(s.high) << 64) | s.key) >> (8*(s.size-8)));
                size_t k = index_for(long_hash(s.key,tail), 17);
                for (unsigned i=0;i<4;++i,k=(k+1)&(longer.size()-1)) {
                    if (!longer[k].size) { longer[k]={s.key,tail,join.result,s.size}; break; }
                }
            }
        }
    }

    Id rank(Id a, Id b) const {
        const uint64_t key = (uint64_t(a) << 20) | b;
        size_t pos = index_for(key, pair_bits);
        while (slots[pos]) {
            const auto v = slots[pos];
            if ((v >> 24) == key) return Id(v & 0xffffff) - 1;
            pos = (pos + 1) & (slots.size() - 1);
        }
        return missing;
    }

    Id match(const Byte* s, size_t n, size_t available) const {
        if (n <= 8) {
            uint64_t key;
            if (available >= 8) {
                std::memcpy(&key,s,8);
                key &= UINT64_MAX >> ((8-n)*8);
            } else key = word_key(s, unsigned(n));
            size_t k = index_for(key, word_bits);
            for (unsigned i=0;i<4;++i,k=(k+1)&(words.size()-1)) {
                const auto& w = words[k];
                if (w.size == n && w.data == key) return w.id;
                if (!w.size) break;
            }
        } else if (n <= 16) {
            uint64_t a,b;
            std::memcpy(&a,s,8);
            std::memcpy(&b,s+n-8,8);
            size_t k = index_for(long_hash(a,b),17);
            for (unsigned i=0;i<4;++i,k=(k+1)&(longer.size()-1)) {
                const auto& w = longer[k];
                if (w.first == a && w.last == b && w.size == n) return w.id;
                if (!w.size) break;
            }
        }
        if (direct_lead[*s]) {
            const auto it = direct.find(std::string(reinterpret_cast<const char*>(s), n));
            if (it != direct.end()) return it->second;
        }
        return missing;
    }
};
}  // namespace ranked_text

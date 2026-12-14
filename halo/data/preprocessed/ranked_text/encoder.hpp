// Whole-document encoder. A join removes a boundary and can never put it back.
#pragma once
#include "boundaries.hpp"
#include <queue>

namespace ranked_text {
using Ptr = const Byte*;

inline unsigned width(Byte c) { return 1 + (c >= 0xc0) + (c >= 0xe0) + (c >= 0xf0); }

// Called after input validation. Byte-level model spans remain on character boundaries.
inline Id code(Ptr p) {
    if (*p < 0x80) return *p;
    if (*p < 0xe0) return ((*p & 31) << 6) | (p[1] & 63);
    if (*p < 0xf0) return ((*p & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63);
    return ((*p & 7) << 18) | ((p[1] & 63) << 12) | ((p[2] & 63) << 6) | (p[3] & 63);
}

struct Encoder {
    using Normalize = int64_t (*)(Ptr, size_t, Byte*, size_t);
    const Grammar& g;
    std::vector<Id> symbols;
    std::vector<Id> prev, next;
    std::vector<Byte> normalized;
    Normalize normalize = nullptr;
    Id* limit = nullptr;
    Ptr available = nullptr;
    explicit Encoder(const Grammar& graph) : g(graph) {}

    // Keep only incident priority changes. Entries referring to a consumed edge are stale.
    Id* large(Id* x, Id n, Id* dst) {
        using Item = std::pair<Id, Id>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
        next.resize(n);
        prev.resize(n);
        auto offer = [&](Id left) {
            if (left != missing && next[left] < n) {
                Id rank = g.rank(x[left], x[next[left]]);
                if (rank != missing) queue.emplace(rank, left);
            }
        };
        for (Id i = 0; i < n; ++i) {
            prev[i] = i - 1;
            next[i] = i + 1;
            offer(i);
        }
        while (!queue.empty()) {
            auto [rank, i] = queue.top();
            queue.pop();
            const Id j = next[i];
            const auto& join = g.joins[rank];
            if (j >= n || x[i] != join.left || x[j] != join.right) continue;
            x[i] = join.result;
            x[j] = missing;
            next[i] = next[j];
            if (next[i] < n) prev[next[i]] = i;
            offer(prev[i]);
            offer(i);
        }
        for (Id i = 0; i < n; i = next[i]) *dst++ = x[i];
        return dst;
    }

    Id* reduce(Id* x, Id n, Id* dst, bool split_required) {
        // A miss in a complete spelling table proves at least two tokens survive.
        // In particular, a third-to-last symbol needs just one priority comparison.
        if (split_required && n <= 2) return std::copy_n(x, n, dst);
        if (n > 32) return large(x, n, dst);
        Id ranks[32];
        for (Id i = 1; i < n; ++i) ranks[i - 1] = g.rank(x[i - 1], x[i]);
        while (n > 1) {
            if (n == 3 && split_required) {
                if (ranks[0] < missing && ranks[0] <= ranks[1]) {
                    dst[0] = g.result(ranks[0]);
                    dst[1] = x[2];
                    return dst + 2;
                }
                if (ranks[1] != missing) {
                    dst[0] = x[0];
                    dst[1] = g.result(ranks[1]);
                    return dst + 2;
                }
                break;
            }
            Id at = 0, best = ranks[0];
            for (Id i = 1; i + 1 < n; ++i) {
                if (ranks[i] < best) {
                    best = ranks[i];
                    at = i;
                }
            }
            if (best == missing) break;
            x[at] = g.result(best);
            --n;
            if (at + 1 < n) {
                std::memmove(x + at + 1, x + at + 2, (n - at - 1) * sizeof(Id));
                if (at + 2 < n) std::memmove(ranks + at + 1, ranks + at + 2, (n - at - 2) * sizeof(Id));
                ranks[at] = g.rank(x[at], x[at + 1]);
            }
            if (at) ranks[at - 1] = g.rank(x[at - 1], x[at]);
        }
        return std::copy_n(x, n, dst);
    }

    template <bool character> Id* piece(Ptr start, Ptr end, Id* dst) {
        size_t n = size_t(end - start);
        if (n == 0) return dst;
        if (n == 1 && g.ascii[*start] != missing) {
            *dst++ = g.ascii[*start];
            return dst;
        }
        if (n == 2 && (!character || *start < 128)) {
            const Id both = g.byte_pairs[start[0] + (start[1] << 8)];
            if (both != missing)
                *dst++ = both;
            else {
                *dst++ = g.ascii[start[0]];
                *dst++ = g.ascii[start[1]];
            }
            return dst;
        }
        const Id known = g.match(start, n, size_t(available - start));
        if (known != missing) {
            *dst++ = known;
            return dst;
        }
        Id stack[32];
        if (n > 32) symbols.resize(n);
        Id* x = n <= 32 ? stack : symbols.data();
        Id count = 0;
        Ptr p = start;
        while (p < end) {
            if constexpr (character) {
                if (*p >= 128) {
                    Id symbol = g.scalar[code(p)];
                    const auto step = width(*p);
                    if (symbol != missing)
                        x[count++] = symbol;
                    else
                        for (unsigned j = 0; j < step; ++j) x[count++] = g.bytes[p[j]];
                    p += step;
                    continue;
                }
            }
            if (end - p >= 2) {
                // The preceding edge wins a tie. The following edge loses it.
                // Gemma uses scalar boundaries, so defer either non-ASCII seam.
                const auto& edge = g.gate(p);
                const Id k = edge.candidate;
                if (k != missing && (p == start || ((!character || p[-1] < 128) && k < g.gate(p - 1).left)) &&
                    (p + 2 == end || ((!character || p[2] < 128) && k <= g.gate(p + 1).right))) {
                    x[count++] = edge.id;
                    p += 2;
                    continue;
                }
            }
            x[count++] = g.ascii[*p++];
        }
        return reduce(x, count, dst, !character && n <= 16 && g.complete);
    }

    Id* sentence(Ptr start, Ptr end, Id* dst) {
        // No reachable join spans a cut absent from the terminal adjacency relation.
        // Around a non-ASCII scalar conservatively defer both seams to the exact reducer.
        Ptr piece_start = start;
        Ptr base = start;
        for (; end - base >= 32; base += 31) {
            Id cuts = Block::scan<gemma>(base).graph_cuts();
            while (cuts) {
                const Ptr edge = base + __builtin_ctz(cuts);
                dst = piece<true>(piece_start, edge, dst);
                piece_start = edge;
                cuts &= cuts - 1;
            }
        }
        for (Ptr p = base + 1; p < end; ++p) {
            if ((p[-1] | *p) < 128 && !g.adjacent[p[-1]][*p]) {
                dst = piece<true>(piece_start, p, dst);
                piece_start = p;
            }
        }
        return piece<true>(piece_start, end, dst);
    }

    Byte flags(Ptr p) const { return g.classes[code(p)]; }
    static bool newline(Byte b) { return b == '\r' || b == '\n'; }

    // The first regex arm is U*D+ where marks, modifier and other letters
    // belong to both U and D. Save the longest backtracking point as we scan.
    Ptr mixed_word(Ptr p, Ptr end) const {
        Ptr q = p, back = p;
        while (q != end && (flags(q) & upper)) {
            bool both = flags(q) & lower;
            q += width(*q);
            if (both) back = q;
        }
        if (q < end && (flags(q) & lower)) {
            do q += width(*q);
            while (q != end && (flags(q) & lower));
            return q;
        }
        return back != p ? back : q;
    }

    template <bool is_qwen> Ptr word_end(Ptr p, Ptr end) const {
        if (p == end) return p;
        if constexpr (is_qwen) {
            while (p != end && (flags(p) & letter)) p += width(*p);
            return p;
        } else {
            if (!(flags(p) & (upper | lower))) return p;
            return mixed_word(p, end);
        }
    }

    Ptr contraction(Ptr p, Ptr end) const {
        if (p != end && *p == '\'' && end - p >= 2) {
            const int a = p[1] | 32;
            if ((flags(p + 1) & folded_s) || a == 't' || a == 'm' || a == 'd') return p + 1 + width(p[1]);
            if (end - p >= 3 && (((a == 'r' || a == 'v') && (p[2] | 32) == 'e') || (a == 'l' && (p[2] | 32) == 'l')))
                return p + 3;
        }
        return p;
    }

    template <Family type> Ptr split(Ptr p, Ptr end) const {
        constexpr bool is_qwen = type == qwen;
        if constexpr (is_qwen) {
            Ptr closer = contraction(p, end);
            if (closer != p) return closer;
        }
        auto finish = [&](Ptr q) {
            if constexpr (type == o200k) return contraction(q, end);
            return q;
        };
        const Byte f = flags(p);
        Ptr after = p + width(*p);
        if (f & number) {
            if constexpr (type == o200k) {
                for (int i = 1; i < 3 && after != end && (flags(after) & number); ++i) after += width(*after);
            }
            return after;
        }
        if (!(f & letter) && !newline(*p)) {
            const Ptr hit = word_end<is_qwen>(after, end);
            if (hit != after) return finish(hit);
        }
        if (f & (is_qwen ? letter : (upper | lower))) {
            const Ptr hit = word_end<is_qwen>(p, end);
            if (hit != p) return finish(hit);
        }
        Ptr q = p + (*p == ' ');
        if (q != end && !(flags(q) & (space | letter | number))) {
            do q += width(*q);
            while (q != end && !(flags(q) & (space | letter | number)));
            while (q != end && (newline(*q) || (!is_qwen && *q == '/'))) ++q;
            return q;
        }
        if (!(f & space)) return after;
        q = p;
        Ptr last = p, cr = p;
        do {
            last = q;
            q += width(*q);
            if (newline(*last)) cr = q;
        } while (q != end && (flags(q) & space));
        if (cr != p) return cr;
        return (q == end || last == p) ? q : last;
    }

    template <Family type> Id* byte_level(Ptr p, Ptr end, Id* dst) {
        while (end - p >= 32) {
            const Ptr base = p;
            const Block block = Block::scan<type>(base);
            Id cuts = block.regex_cuts<type>();
            if (cuts) {
                do {
                    const Ptr q = base + __builtin_ctz(cuts);
                    dst = piece<false>(p, q, dst);
                    p = q;
                    cuts &= cuts - 1;
                } while (cuts);
            } else {
                Ptr q = split<type>(p, end);
                dst = piece<false>(p, q, dst);
                p = q;
            }
        }
        while (p != end) {
            Ptr q = split<type>(p, end);
            dst = piece<false>(p, q, dst);
            p = q;
        }
        return dst;
    }

    Id* ordinary(Ptr p, Ptr end, Id* dst) {
        if (p == end) return dst;
        if (normalize) {
            // An ASCII starter can never be the second member of a canonical
            // composition. The last such starter before a risky scalar and the
            // next one after it therefore delimit an independent NFC interval.
            Ptr left = end, right = p, starter = p;
            for (Ptr q = p; q < end; q += width(*q)) {
                if (*q < 128)
                    starter = q;
                else if (flags(q) & check_nfc) {
                    if (left == end) left = starter;
                    right = q + width(*q);
                }
            }
            if (left != end) {
                while (right != end && *right >= 128) ++right;
                const auto prefix = size_t(left - p), suffix = size_t(end - right);
                normalized.resize(prefix + 4 * size_t(right - left) + 16 + suffix);
                std::memcpy(normalized.data(), p, prefix);
                const size_t cap = normalized.size() - prefix - suffix;
                const auto n = normalize(left, size_t(right - left), normalized.data() + prefix, cap);
                require(n >= 0 && size_t(n) <= cap);
                std::memcpy(normalized.data() + prefix + n, right, suffix);
                p = normalized.data();
                end = p + prefix + size_t(n) + suffix;
            }
        }
        if (limit - dst < end - p) throw std::length_error("Need more output");
        available = end;
        if (g.family == gemma) return sentence(p, end, dst);
        if (g.family == qwen) return byte_level<qwen>(p, end, dst);
        if (g.family == o200k) return byte_level<o200k>(p, end, dst);
        return byte_level<tekken>(p, end, dst);
    }

    Id* encode(Ptr start, Ptr end, Id* dst) {
        Ptr p = start;
        while (p != end) {
            if ((*p != '<' && *p != '[') || !g.extra[0][*p]) {
                ++p;
                continue;
            }
            Id state = 0, best = missing;
            Ptr last = p;
            for (Ptr q = p; q != end && *q < 128; ++q) {
                state = g.extra[state][*q];
                if (!state) break;
                if (g.terminal[state] != missing) {
                    best = g.terminal[state];
                    last = q + 1;
                }
            }
            if (best == missing) {
                ++p;
                continue;
            }
            dst = ordinary(start, p, dst);
            if (dst == limit) throw std::length_error("Need more output");
            *dst++ = best;
            p = start = last;
        }
        return ordinary(start, end, dst);
    }
};
} // namespace ranked_text

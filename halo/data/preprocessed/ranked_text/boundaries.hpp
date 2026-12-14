// Every set bit is a provably independent cut *before* that byte.
// Bit zero belongs to the previous block. We restart from the last emitted cut.
#pragma once
#include "grammar.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ranked_text {
struct Block {
    Id alpha = 0, digit = 0, blank = 0, right_angle = 0, high = 0;
    Id capital = 0, unusual = 0, quote = 0;
    template <Family family> static Block scan(const Byte* p) {
        Block m;
#if defined(__AVX2__)
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        auto splat = [](int c) { return _mm256_set1_epi8(char(c)); };
        auto bits = [](__m256i value) { return Id(_mm256_movemask_epi8(value)); };
        auto eq = [&](int c) { return bits(_mm256_cmpeq_epi8(v, splat(c))); };
        // Slide a closed unsigned interval to the bottom of the signed range.
        auto range = [&](__m256i bytes, int lo, int hi) {
            return bits(_mm256_cmpgt_epi8(splat(hi - lo - 127), _mm256_add_epi8(bytes, splat(128 - lo))));
        };
        m.alpha = range(_mm256_or_si256(v, splat(32)), 'a', 'z');
        m.digit = range(v, '0', '9');
        m.blank = eq(' ');
        if constexpr (family == gemma) {
            m.right_angle = eq('>');
            m.high = bits(v);
        } else {
            m.unusual = bits(_mm256_cmpgt_epi8(splat(32), v)); // control or non-ASCII
            if constexpr (family != tekken) m.quote = eq('\'');
            if constexpr (family != qwen) m.capital = range(v, 'A', 'Z');
        }
#else
        for (int i = 0; i < 32; ++i) {
            const unsigned c = p[i], bit = 1u << i;
            if ((c | 32u) - 'a' < 26u) m.alpha |= bit;
            if (c - '0' < 10u) m.digit |= bit;
            if (c == ' ') m.blank |= bit;
            if (c == '>') m.right_angle |= bit;
            if (c & 128u) m.high |= bit;
            if (c - 'A' < 26u) m.capital |= bit;
            if (c < 32 || c >= 128) m.unusual |= bit;
            if (c == '\'') m.quote |= bit;
        }
#endif
        return m;
    }

    // Superset of all terminal pairs that the loaded graph can ever join.
    // The graph loader verifies this inclusion before allowing these masks.
    Id graph_cuts() const {
        const Id other = ~(alpha | digit | blank);
        const Id maybe = (high | (high << 1)) | (alpha & ((alpha | blank) << 1)) | (other & ((other | blank) << 1)) |
                         (blank & ((right_angle | blank) << 1));
        return ~maybe & ~1u;
    }

    template <Family family> Id regex_cuts() const {
        // Only the plain ASCII sublanguage. The scalar recognizer owns any
        // unfinished piece touching the first exceptional byte, including its prefix.
        Id stop = unusual | (blank & (blank << 1));
        if constexpr (family != tekken) stop |= quote;
        // The first three ASCII numbers form one group. At the fourth
        // consecutive number, restart at the beginning of that group.
        if constexpr (family == o200k) stop |= digit & (digit << 1) & (digit << 2) & (digit << 3);
        const Id valid = (stop & (0u - stop)) - 1u;
        const Id punct = ~(alpha | digit | blank);
        const Id new_punct = punct & ~((punct | blank) << 1);
        Id in_word = alpha & ((alpha | blank | new_punct) << 1);
        if constexpr (family != qwen) in_word &= ~(capital & ((alpha & ~capital) << 1));
        const Id in_punct = punct & ((punct | blank) << 1);
        Id keep = in_word | in_punct | 1u;
        if constexpr (family == o200k) keep |= digit & (digit << 1);
        return valid & ~keep;
    }
};
} // namespace ranked_text

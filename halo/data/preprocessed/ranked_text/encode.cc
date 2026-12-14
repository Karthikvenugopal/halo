#include "encoder.hpp"

namespace ranked_text {
// A normalizer is needed only on a string containing a nonstarter or NFC_QC != Yes.
// The regex sees the normalized string; literal special tokens are recognized before it.
struct Scan {
    bool nfc, special;
};
static Scan validate(const Grammar& g, Ptr p, Ptr end) {
    bool nfc = false;
    bool special = false;
    while (p != end) {
#if defined(__AVX2__)
        while (end - p >= 32) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            const auto tag = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('<'));
            const auto bracket = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('['));
            special |= _mm256_movemask_epi8(_mm256_or_si256(tag, bracket)) != 0;
            const Id hi = Id(_mm256_movemask_epi8(v));
            if (hi) {
                p += __builtin_ctz(hi);
                break;
            }
            p += 32;
        }
        if (p == end) break;
#endif
        if (*p < 128) {
            special |= (*p == '<' || *p == '[');
            ++p;
            continue;
        }
        const auto n = width(*p);
        require(*p >= 0xc2 && *p <= 0xf4 && end - p >= n);
        for (unsigned i = 1; i < n; ++i) require((p[i] & 0xc0) == 0x80);
        const Id scalar = code(p);
        require((n < 3 || scalar >= 0x800) && (n < 4 || scalar >= 0x10000) && scalar <= 0x10ffff &&
                !(0xd800 <= scalar && scalar < 0xe000));
        if (g.family == qwen && (g.classes[scalar] & check_nfc)) nfc = true;
        p += n;
    }
    return {nfc, special};
}

extern "C" void* rt_open(Ptr data, size_t n) noexcept {
    try {
        return new Grammar({data, data + n});
    } catch (...) {
        return nullptr;
    }
}
extern "C" void rt_close(Grammar* g) noexcept { delete g; }

// Each input is either an Arrow values buffer plus offsets, or a Parquet PLAIN page.
// Never concatenate documents. Reject empty inputs before inserting a terminator.
extern "C" int64_t rt_encode(const Grammar* g, Ptr data, size_t bytes, const Id* offsets, Id rows, int eos, Id* out,
                             size_t capacity, Id* boundaries, Encoder::Normalize norm) noexcept {
    try {
        Encoder engine(*g);
        engine.limit = out + capacity;
        Id* cursor = out;
        Id kept = 0;
        boundaries[0] = 0;
        size_t pos = 0;
        for (Id row = 0; row < rows; ++row) {
            size_t len = 0;
            if (offsets) {
                require(offsets[row] == pos && offsets[row + 1] >= pos);
                len = offsets[row + 1] - pos;
            } else {
                require(bytes - pos >= 4);
                Id n;
                std::memcpy(&n, data + pos, 4);
                pos += 4;
                len = n;
            }
            require(len <= bytes - pos);
            if (!len) continue;
            const auto start = data + pos;
            pos += len;
            const auto [needs, special] = validate(*g, start, data + pos);
            require(!needs || norm);
            engine.normalize = needs ? norm : nullptr;
            cursor = special ? engine.encode(start, data + pos, cursor) : engine.ordinary(start, data + pos, cursor);
            if (eos >= 0) {
                if (cursor == engine.limit) return -2;
                *cursor++ = Id(eos);
            }
            require(cursor - out <= INT32_MAX);
            if (cursor - out != boundaries[kept]) {
                ++kept;
                boundaries[kept] = Id(cursor - out);
            }
        }
        require(pos == bytes);
        return kept;
    } catch (const std::length_error&) {
        return -2;
    } catch (const std::bad_alloc&) {
        return -3;
    } catch (...) {
        return -1;
    }
}
} // namespace ranked_text

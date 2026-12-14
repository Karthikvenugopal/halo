// Stable best fit by length buckets and a two-level bitset for nonempty capacities.
#include "grammar.hpp"

namespace ranked_text {
struct Slice {
    const Id* offsets;
    const Id* ids;
    size_t size;
    size_t rows;
};
struct Document {
    const Id* data;
    Id length;
    Id next = missing;
};
struct Bin {
    Id first, last, next;
};

struct Queue {
    Id head = missing, tail = missing;
    template <class T> void push(std::vector<T>& nodes, Id i) {
        if (head == missing)
            head = i;
        else
            nodes[tail].next = i;
        tail = i;
        nodes[i].next = missing;
    }
    template <class T> Id pop(const std::vector<T>& nodes) {
        const Id i = head;
        head = nodes[i].next;
        return i;
    }
};

struct Availability {
    std::vector<uint64_t> leaf, directory;
    explicit Availability(Id n) : leaf((n + 63) / 64), directory((n + 4095) / 4096) {}
    void add(Id n) {
        leaf[n >> 6] |= UINT64_C(1) << (n & 63);
        directory[n >> 12] |= UINT64_C(1) << ((n >> 6) & 63);
    }
    void erase(Id n) {
        auto& word = leaf[n >> 6];
        word &= ~(UINT64_C(1) << (n & 63));
        if (!word) directory[n >> 12] &= ~(UINT64_C(1) << ((n >> 6) & 63));
    }
    Id lower_bound(Id n) const {
        Id i = n >> 6;
        if (const auto v = leaf[i] & (~UINT64_C(0) << (n & 63))) return 64 * i + __builtin_ctzll(v);
        ++i;
        for (Id j = i >> 6; j < directory.size(); ++j) {
            if (const auto d = directory[j] & (~UINT64_C(0) << (i & 63))) {
                Id k = 64 * j + __builtin_ctzll(d);
                return 64 * k + __builtin_ctzll(leaf[k]);
            }
            i = 0;
        }
        return missing;
    }
};

// One TRL map window, regardless of how many Arrow chunks intersect it.
extern "C" int64_t rt_pack(const Slice* slices, size_t n, Id rows, Id width, Id* out, size_t capacity, Id* bounds,
                           Id* lens, Id* parts) noexcept {
    try {
        require(width && width <= 65536 && rows && rows <= 65536 && capacity <= INT32_MAX);
        std::vector<Document> docs;
        docs.reserve(rows);
        std::vector<Queue> pending(width + 1), by_space(width);
        size_t count = 0, total = 0;
        for (size_t i = 0; i < n; ++i) {
            auto& block = slices[i];
            require(block.rows <= rows - count);
            count += block.rows;
            for (size_t j = 0; j < block.rows; ++j) {
                Id a = block.offsets[j], b = block.offsets[j + 1];
                require(a <= b && b <= block.size);
                if (a == b) continue;
                Id len = std::min(width, b - a);
                total += len;
                docs.push_back({block.ids + a, len});
                pending[len].push(docs, Id(docs.size() - 1));
            }
        }
        require(count == rows && total <= capacity);
        Availability available(width + 1);
        std::vector<Bin> bins;
        bins.reserve(docs.size());
        for (Id len = width; len; --len) {
            auto& chain = pending[len];
            while (chain.head != missing) {
                Id item = chain.pop(docs);
                docs[item].next = missing;
                Id index, rest;
                const Id slot = available.lower_bound(len);
                if (slot == missing) {
                    index = Id(bins.size());
                    bins.push_back({item, item, missing});
                    rest = width - len;
                } else {
                    auto& q = by_space[slot];
                    index = q.pop(bins);
                    if (q.head == missing) available.erase(slot);
                    docs[bins[index].last].next = item;
                    bins[index].last = item;
                    rest = slot - len;
                }
                if (rest) {
                    by_space[rest].push(bins, index);
                    available.add(rest);
                }
            }
        }
        Id tokens = 0, lengths = 0, k = 0;
        parts[0] = bounds[0] = 0;
        for (const auto& bin : bins) {
            for (Id p = bin.first; p != missing; p = docs[p].next) {
                const auto& doc = docs[p];
                std::memcpy(out + tokens, doc.data, sizeof(Id) * doc.length);
                tokens += doc.length;
                lens[lengths++] = doc.length;
            }
            ++k;
            parts[k] = lengths;
            bounds[k] = tokens;
        }
        require(tokens == total && lengths == docs.size());
        return k;
    } catch (const std::bad_alloc&) {
        return -3;
    } catch (...) {
        return -1;
    }
}
} // namespace ranked_text

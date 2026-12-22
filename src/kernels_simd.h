// Vector versions of the stages, included once per instruction set after its vector type V is defined.
// Everything here has internal linkage and avoids inline library functions: code built for one instruction set
// must never be the copy the linker keeps for another.
//
// V provides: size, type, load, store, zero, set1, subs (unsigned saturating), min, or_, and_, andnot (~a & b), eq,
// select (mask, a, b), any (any bit set), sharp (compares sums of bytes), find (first set byte of a mask, or size).
// The names ending in 16 do the same on 16 bit lanes. pack_mask joins two 16 bit masks to one byte mask,
// widen_lo and widen_hi split a byte mask into two 16 bit ones; all three keep the order of the pixels.
#include "kernels.h"

namespace {

typedef V::type Vec;

inline int absi(int a) {
    return a < 0 ? -a : a;
}

inline int clamp_int(int a, int peak) {
    return a < 0 ? 0 : (a > peak ? peak : a);
}

template<typename T>
struct Lanes;

template<>
struct Lanes<uint8_t> {
    typedef int Wide;       // holds pixel * 2 * 65536
    static constexpr int peak = 255;
    static Vec set1(int a) { return V::set1(a); }
    static Vec subs(Vec a, Vec b) { return V::subs(a, b); }
    static Vec min(Vec a, Vec b) { return V::min(a, b); }
    static Vec eq(Vec a, Vec b) { return V::eq(a, b); }
    template<bool less>
    static Vec sharp(Vec a, Vec b, Vec c, Vec d, Vec e, Vec f) { return V::template sharp<less>(a, b, c, d, e, f); }
};

template<>
struct Lanes<uint16_t> {
    typedef int64_t Wide;
    static constexpr int peak = 65535;
    static Vec set1(int a) { return V::set1_16(a); }
    static Vec subs(Vec a, Vec b) { return V::subs16(a, b); }
    static Vec min(Vec a, Vec b) { return V::min16(a, b); }
    static Vec eq(Vec a, Vec b) { return V::eq16(a, b); }
    template<bool less>
    static Vec sharp(Vec a, Vec b, Vec c, Vec d, Vec e, Vec f) { return V::template sharp16<less>(a, b, c, d, e, f); }
};

// first position in [pos, limit) with this value, else limit; may read up to one vector past limit
inline int find_value(const BYTE *d, int pos, int limit, Vec value) {
    for (; pos < limit; pos += V::size) {
        int i = V::find(V::eq(V::load(d + pos), value));
        if (i < V::size)
            return pos + i < limit ? pos + i : limit;
    }
    return limit;
}

// Extremum test at distance r. white swaps the direction of all differences.
template<bool white, typename T>
inline bool is_extrem(const T *s, int r, int mindif, int asym) {
    int sign = white ? -1 : 1;
    return sign * (s[-r] - s[0]) > mindif && sign * (s[r] - s[0]) > mindif
        && absi(s[-r - 1] - s[r + 1]) <= asym
        && sign * (2 * (s[-r] + s[r]) - (s[-r + 1] + s[r - 1] + s[-r - 1] + s[r + 1])) > 0;
}

// Same for one vector of pixels. Returns false, with mask unset, if there is no extremum among them.
template<bool white, typename T>
inline bool extrem_lanes(const T *s, int r, Vec mindif, Vec asym, Vec &mask) {
    typedef Lanes<T> L;
    Vec c = V::load(s), l = V::load(s - r), rr = V::load(s + r);
    Vec dl = white ? L::subs(c, l) : L::subs(l, c);
    Vec dr = white ? L::subs(c, rr) : L::subs(rr, c);
    Vec far_enough = L::subs(L::min(dl, dr), mindif); // nonzero where both differences exceed mindif
    Vec lo = V::load(s - r - 1), ro = V::load(s + r + 1);
    Vec too_asym = L::subs(V::or_(L::subs(lo, ro), L::subs(ro, lo)), asym);
    Vec m = V::andnot(L::eq(far_enough, V::zero()), L::eq(too_asym, V::zero()));
    if (!V::any(m))
        return false;
    mask = V::and_(m, L::template sharp<white>(l, rr, V::load(s - r + 1), V::load(s + r - 1), lo, ro));
    return true;
}

// V::size pixels to a byte mask
template<bool white>
inline bool extrem_mask(const uint8_t *s, int r, Vec mindif, Vec asym, Vec &mask) {
    return extrem_lanes<white>(s, r, mindif, asym, mask);
}

template<bool white>
inline bool extrem_mask(const uint16_t *s, int r, Vec mindif, Vec asym, Vec &mask) {
    Vec m0 = V::zero(), m1 = V::zero();
    bool any0 = extrem_lanes<white>(s, r, mindif, asym, m0);
    bool any1 = extrem_lanes<white>(s + V::size / 2, r, mindif, asym, m1);
    if (!any0 && !any1)
        return false;
    mask = V::pack_mask(m0, m1);
    return true;
}

template<bool white, typename T>
void get_extrems_t(const T *VS_RESTRICT s, ptrdiff_t src_pitch, int row_size, int height, BYTE *VS_RESTRICT d, int mindif, int asym, int r) {
    const Vec vmindif = Lanes<T>::set1(clamp_int(mindif, Lanes<T>::peak)), vasym = Lanes<T>::set1(clamp_int(asym, Lanes<T>::peak)), extrem = V::set1(SD_EXTREM);
    const int start = r + 1, end = row_size - r - 1;

    for (int h = 0; h < height; h++) {
        for (int x = 0; x < start; x++)
            d[x] = SD_NULL;
        if (end - start >= V::size) {
            for (int x = start; x < end; x += V::size) {
                if (x > end - V::size)
                    x = end - V::size;  // the last vector overlaps the one before
                Vec m;
                V::store(d + x, extrem_mask<white>(s + x, r, vmindif, vasym, m) ? V::and_(m, extrem) : V::zero());
            }
        } else {
            for (int x = start; x < end; x++)
                d[x] = is_extrem<white>(s + x, r, mindif, asym) ? SD_EXTREM : SD_NULL;
        }
        for (int x = end; x < row_size; x++)
            d[x] = SD_NULL;
        s += src_pitch;
        d += row_size;
    }
}

template<bool white, typename T>
void remove_min_extrems_t(const T *VS_RESTRICT s, ptrdiff_t src_pitch, int row_size, int height, BYTE *VS_RESTRICT d, int mindif, int asym, int r) {
    const Vec vmindif = Lanes<T>::set1(clamp_int(mindif, Lanes<T>::peak)), vasym = Lanes<T>::set1(clamp_int(asym, Lanes<T>::peak));
    const int start = r + 1, end = row_size - r - 1;

    for (int h = 0; h < height; h++) {
        if (end - start >= V::size) {
            for (int x = start; x < end; x += V::size) {
                if (x > end - V::size)
                    x = end - V::size;
                Vec old = V::load(d + x), m;
                if (V::any(old) && extrem_mask<white>(s + x, r, vmindif, vasym, m))
                    V::store(d + x, V::andnot(m, old));
            }
        } else {
            for (int x = start; x < end; x++) {
                if (is_extrem<white>(s + x, r, mindif, asym))
                    d[x] = SD_NULL;
            }
        }
        s += src_pitch;
        d += row_size;
    }
}

template<typename T>
void get_extrems(const BYTE *VS_RESTRICT src_data, ptrdiff_t src_pitch, int row_size, int height, BYTE *VS_RESTRICT d, int mindif, int asym, int maxwidth) {
    const T *VS_RESTRICT s = reinterpret_cast<const T *>(src_data);
    src_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    if (mindif > 0)
        get_extrems_t<false>(s, src_pitch, row_size, height, d, mindif, asym, (maxwidth + 1) / 2);
    else
        get_extrems_t<true>(s, src_pitch, row_size, height, d, -mindif, asym, (maxwidth + 1) / 2);
}

template<typename T>
void remove_min_extrems(const BYTE *VS_RESTRICT src_data, ptrdiff_t src_pitch, int row_size, int height, BYTE *VS_RESTRICT d, int mindif, int asym, int removewidth) {
    const T *VS_RESTRICT s = reinterpret_cast<const T *>(src_data);
    src_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    if (mindif > 0)
        remove_min_extrems_t<false>(s, src_pitch, row_size, height, d, mindif, asym, (removewidth + 1) / 2);
    else
        remove_min_extrems_t<true>(s, src_pitch, row_size, height, d, -mindif, asym, (removewidth + 1) / 2);
}

// The map holds only SD_NULL and SD_EXTREM here, and only rows already visited are written.
void close_gaps(BYTE *VS_RESTRICT d, int rows, int height, int maxgap) {
    if (maxgap < 2)
        return;
    for (int h = maxgap; h < height; h++) {
        BYTE *row = d + static_cast<ptrdiff_t>(h) * rows;
        if (rows >= V::size) {
            for (int x = 0; x < rows; x += V::size) {
                if (x > rows - V::size)
                    x = rows - V::size;
                Vec v = V::load(row + x);
                if (!V::any(v))
                    continue;
                BYTE *p = row + x;
                for (int j = 1; j < maxgap; j++) {
                    p -= rows;
                    V::store(p, V::or_(V::load(p), v));
                }
            }
        } else {
            for (int x = 0; x < rows; x++) {
                if (row[x] == SD_EXTREM) {
                    for (int j = 1; j < maxgap; j++)
                        row[x - static_cast<ptrdiff_t>(j) * rows] = SD_EXTREM;
                }
            }
        }
    }
}

// Follows a scratch down from p (column r), turning maskold into masknew. Returns its length.
inline int trace_scratch(BYTE *p, int r, int rows, int max_len, int maxwidth, float maxangle, BYTE maskold, BYTE masknew) {
    int col = r + 1;    // centered to scratch for maxwidth=3
    p -= r;             // start of the row
    int len;
    for (len = 0; len < max_len; len++) {
        BYTE *c = p + col;
        int found = -1;
        if (maxwidth >= 3) {
            if (c[-2] == maskold) {
                c[-2] = masknew;
                found = col - 2;
            }
            if (c[2] == maskold) {
                c[2] = masknew;
                found = col + 2;
            }
        }
        if (c[-1] == maskold) {
            c[-1] = masknew;
            found = col - 1;
        }
        if (c[1] == maskold) {
            c[1] = masknew;
            found = col + 1;
        }
        if (c[0] == maskold) {
            c[0] = masknew;
            found = col;
        }
        // extrema keep clear of the row ends, so found never leaves the row
        if (found < 0 || !(maxwidth + len * maxangle / 57 > absi(found - r)))
            break;      // gap or angle too large: end of the scratch
        col = found;
        p += rows;
    }
    return len;
}

void test_scratches(BYTE *VS_RESTRICT d, int rows, int height, int maxwidth, int minlens, int maxlens, float maxangle) {
    const Vec extrem = V::set1(SD_EXTREM);
    for (int h = 0; h < height; h++) {
        for (int r = find_value(d, 2, rows - 2, extrem); r < rows - 2; r = find_value(d, r + 1, rows - 2, extrem)) {
            int len = trace_scratch(d + r, r, rows, height - h, maxwidth, maxangle, SD_EXTREM, SD_TESTED);
            trace_scratch(d + r, r, rows, height - h, maxwidth, maxangle, SD_TESTED, len >= minlens && len <= maxlens ? SD_GOOD : SD_REJECT);
        }
        d += rows;
    }
}

inline void mark_pixels(uint8_t *p, Vec m, Vec value) {
    V::store(p, V::select(m, value, V::load(p)));
}

inline void mark_pixels(uint16_t *p, Vec m, Vec value) {
    V::store(p, V::select(V::widen_lo(m), value, V::load(p)));
    p += V::size / 2;
    V::store(p, V::select(V::widen_hi(m), value, V::load(p)));
}

template<typename T>
void mark_scratches(BYTE *VS_RESTRICT dest_bytes, ptrdiff_t dest_pitch, int row_size, int height, const BYTE *VS_RESTRICT d, BYTE mask, int value) {
    T *VS_RESTRICT dest_data = reinterpret_cast<T *>(dest_bytes);
    dest_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    const Vec vmask = V::set1(mask), vvalue = Lanes<T>::set1(value);
    for (int h = 0; h < height; h++) {
        int x = 0;
        for (; x <= row_size - V::size; x += V::size) {
            Vec m = V::eq(V::load(d + x), vmask);
            if (V::any(m))
                mark_pixels(dest_data + x, m, vvalue);
        }
        for (; x < row_size; x++) {
            if (d[x] == mask)
                dest_data[x] = static_cast<T>(value);
        }
        dest_data += dest_pitch;
        d += row_size;
    }
}

template<typename T>
void remove_scratches(const BYTE *VS_RESTRICT src_bytes, ptrdiff_t src_pitch, BYTE *VS_RESTRICT dest_bytes, ptrdiff_t dest_pitch,
    const BYTE *VS_RESTRICT blured_bytes, ptrdiff_t blured_pitch, int row_size, int height, const BYTE *VS_RESTRICT d,
    int maxwidth, int keep100, int border, int peak) {
    typedef typename Lanes<T>::Wide Wide;
    const T *VS_RESTRICT src_data = reinterpret_cast<const T *>(src_bytes);
    const T *VS_RESTRICT blured_data = reinterpret_cast<const T *>(blured_bytes);
    T *VS_RESTRICT dest_data = reinterpret_cast<T *>(dest_bytes);
    src_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    blured_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    dest_pitch /= static_cast<ptrdiff_t>(sizeof(T));
    const int rad = maxwidth / 2;
    const int keep256 = (keep100 * 256) / 100;
    const int div2rad2 = (256 * 256) / (2 * rad + 2);
    const int reach = rad + border + 1;     // distance of the reference pixels
    const int start = reach + 1, end = row_size - reach - 1;
    const Vec good = V::set1(SD_GOOD);

    for (int h = 0; h < height; h++) {
        for (int x = find_value(d, start, end, good); x < end; x = find_value(d, x + 1, end, good)) {
            const int left = x;
            while (x < end && d[x + 1] == SD_GOOD)
                x++;
            if (x >= end)
                break;          // reaches into the margin
            if (left == start && d[left - 1] == SD_GOOD)
                continue;       // started in the margin
            const int rowc = (left + x) / 2;
            const T *VS_RESTRICT s = src_data + rowc;
            const T *VS_RESTRICT b = blured_data + rowc;
            T *VS_RESTRICT out = dest_data + rowc;
            const int left_b = b[-reach], right_b = b[reach];
            const int left_s = (256 - keep256) * s[-reach], right_s = (256 - keep256) * s[reach];

            for (int i = -rad; i <= rad; i++) {
                int detail = s[i] - b[i];
                int newdata1 = (keep256 * (detail + left_b) + left_s) / 256;
                int newdata2 = (keep256 * (detail + right_b) + right_s) / 256;
                Wide sum = newdata1 * (rad - i + 1) + newdata2 * (rad + i + 1);
                out[i] = static_cast<T>(clamp_int(static_cast<int>(sum * div2rad2 / (256 * 256)), peak));
            }
            for (int i = -rad - border; i < -rad; i++)
                out[i] = static_cast<T>(clamp_int((keep256 * (s[i] - b[i] + left_b) + left_s) / 256, peak));
            for (int i = rad + 1; i <= rad + border; i++)
                out[i] = static_cast<T>(clamp_int((keep256 * (s[i] - b[i] + right_b) + right_s) / 256, peak));
        }
        src_data += src_pitch;
        dest_data += dest_pitch;
        blured_data += blured_pitch;
        d += row_size;
    }
}

} // namespace

#define DESCRATCH_KERNEL_TABLE(variable, name) \
    extern const DeScratchKernels variable; \
    constexpr DeScratchKernels variable = { \
        name, \
        { get_extrems<uint8_t>, remove_min_extrems<uint8_t>, mark_scratches<uint8_t>, remove_scratches<uint8_t> }, \
        { get_extrems<uint16_t>, remove_min_extrems<uint16_t>, mark_scratches<uint16_t>, remove_scratches<uint16_t> }, \
        close_gaps, test_scratches \
    };

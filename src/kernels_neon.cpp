#include <arm_neon.h>

namespace {

struct V {
    typedef uint8x16_t type;
    static constexpr int size = 16;
    static uint16x8_t words(type a) { return vreinterpretq_u16_u8(a); }
    static type bytes(uint16x8_t a) { return vreinterpretq_u8_u16(a); }
    static type load(const uint8_t *p) { return vld1q_u8(p); }
    static void store(uint8_t *p, type a) { vst1q_u8(p, a); }
    static type load(const uint16_t *p) { return bytes(vld1q_u16(p)); }
    static void store(uint16_t *p, type a) { vst1q_u16(p, words(a)); }
    static type zero() { return vdupq_n_u8(0); }
    static type set1(int a) { return vdupq_n_u8(static_cast<uint8_t>(a)); }
    static type subs(type a, type b) { return vqsubq_u8(a, b); }
    static type min(type a, type b) { return vminq_u8(a, b); }
    static type or_(type a, type b) { return vorrq_u8(a, b); }
    static type and_(type a, type b) { return vandq_u8(a, b); }
    static type andnot(type a, type b) { return vbicq_u8(b, a); }
    static type eq(type a, type b) { return vceqq_u8(a, b); }
    static type select(type m, type a, type b) { return vbslq_u8(m, a, b); }
    static bool any(type a) { return vmaxvq_u8(a) != 0; }
    static int find(type m) {
        // 4 bits per byte
        uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(m), 4)), 0);
        return bits ? __builtin_ctzll(bits) >> 2 : size;
    }

    // mask of 2 * (a + b) > c + d + e + f, or < if less is set
    template<bool less>
    static type sharp(type a, type b, type c, type d, type e, type f) {
        uint16x8_t l0 = vshlq_n_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)), 1);
        uint16x8_t h0 = vshlq_n_u16(vaddl_high_u8(a, b), 1);
        uint16x8_t l1 = vaddq_u16(vaddl_u8(vget_low_u8(c), vget_low_u8(d)), vaddl_u8(vget_low_u8(e), vget_low_u8(f)));
        uint16x8_t h1 = vaddq_u16(vaddl_high_u8(c, d), vaddl_high_u8(e, f));
        return less ? vcombine_u8(vmovn_u16(vcltq_u16(l0, l1)), vmovn_u16(vcltq_u16(h0, h1)))
                    : vcombine_u8(vmovn_u16(vcgtq_u16(l0, l1)), vmovn_u16(vcgtq_u16(h0, h1)));
    }

    static type set1_16(int a) { return bytes(vdupq_n_u16(static_cast<uint16_t>(a))); }
    static type subs16(type a, type b) { return bytes(vqsubq_u16(words(a), words(b))); }
    static type min16(type a, type b) { return bytes(vminq_u16(words(a), words(b))); }
    static type eq16(type a, type b) { return bytes(vceqq_u16(words(a), words(b))); }
    static type pack_mask(type a, type b) { return vuzp1q_u8(a, b); }
    static type widen_lo(type m) { return vzip1q_u8(m, m); }
    static type widen_hi(type m) { return vzip2q_u8(m, m); }

    template<bool less>
    static type sharp16(type a8, type b8, type c8, type d8, type e8, type f8) {
        uint16x8_t a = words(a8), b = words(b8), c = words(c8), d = words(d8), e = words(e8), f = words(f8);
        uint32x4_t l0 = vshlq_n_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(b)), 1);
        uint32x4_t h0 = vshlq_n_u32(vaddl_high_u16(a, b), 1);
        uint32x4_t l1 = vaddq_u32(vaddl_u16(vget_low_u16(c), vget_low_u16(d)), vaddl_u16(vget_low_u16(e), vget_low_u16(f)));
        uint32x4_t h1 = vaddq_u32(vaddl_high_u16(c, d), vaddl_high_u16(e, f));
        return bytes(less ? vcombine_u16(vmovn_u32(vcltq_u32(l0, l1)), vmovn_u32(vcltq_u32(h0, h1)))
                          : vcombine_u16(vmovn_u32(vcgtq_u32(l0, l1)), vmovn_u32(vcgtq_u32(h0, h1))));
    }
};

} // namespace

#include "kernels_simd.h"

DESCRATCH_KERNEL_TABLE(kernels_neon, "NEON")

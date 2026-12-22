// Vector type V for kernels_simd.h: 128 bit by default, 256 bit with DESCRATCH_AVX2, 512 bit with DESCRATCH_AVX512.
#include <immintrin.h>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

inline int lowest_bit(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long i;
    _BitScanForward(&i, v);
    return static_cast<int>(i);
#else
    return __builtin_ctz(v);
#endif
}

#if defined(DESCRATCH_AVX512)

struct V {
    typedef __m512i type;
    static constexpr int size = 64;
    static type load(const void *p) { return _mm512_loadu_si512(p); }
    static void store(void *p, type a) { _mm512_storeu_si512(p, a); }
    static type zero() { return _mm512_setzero_si512(); }
    static type set1(int a) { return _mm512_set1_epi8(static_cast<char>(a)); }
    static type subs(type a, type b) { return _mm512_subs_epu8(a, b); }
    static type min(type a, type b) { return _mm512_min_epu8(a, b); }
    static type or_(type a, type b) { return _mm512_or_si512(a, b); }
    static type and_(type a, type b) { return _mm512_and_si512(a, b); }
    static type andnot(type a, type b) { return _mm512_andnot_si512(a, b); }
    static type eq(type a, type b) { return _mm512_movm_epi8(_mm512_cmpeq_epi8_mask(a, b)); }
    static type select(type m, type a, type b) { return _mm512_ternarylogic_epi32(m, a, b, 0xCA); }
    static bool any(type a) { return _mm512_test_epi32_mask(a, a) != 0; }
    static int find(type m) {
        uint64_t bits = _mm512_movepi8_mask(m);
        uint32_t lo = static_cast<uint32_t>(bits), hi = static_cast<uint32_t>(bits >> 32);
        return lo ? lowest_bit(lo) : (hi ? 32 + lowest_bit(hi) : size);
    }
    static type lo16(type a) { return _mm512_unpacklo_epi8(a, zero()); }
    static type hi16(type a) { return _mm512_unpackhi_epi8(a, zero()); }
    static type add16(type a, type b) { return _mm512_add_epi16(a, b); }
    static type gt16(type a, type b) { return _mm512_movm_epi16(_mm512_cmpgt_epi16_mask(a, b)); }
    static type pack16(type a, type b) { return _mm512_packs_epi16(a, b); }
    static type set1_16(int a) { return _mm512_set1_epi16(static_cast<short>(a)); }
    static type subs16(type a, type b) { return _mm512_subs_epu16(a, b); }
    static type min16(type a, type b) { return _mm512_min_epu16(a, b); }
    static type eq16(type a, type b) { return _mm512_movm_epi16(_mm512_cmpeq_epi16_mask(a, b)); }
    static type lo32(type a) { return _mm512_unpacklo_epi16(a, zero()); }
    static type hi32(type a) { return _mm512_unpackhi_epi16(a, zero()); }
    static type add32(type a, type b) { return _mm512_add_epi32(a, b); }
    static type pack32(type a, type b) { return _mm512_packs_epi32(a, b); }
    static type gt32(type a, type b) { return _mm512_maskz_set1_epi32(_mm512_cmpgt_epi32_mask(a, b), -1); }
    static type pack_mask(type a, type b) { return _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), pack16(a, b)); }
    static type widen_lo(type m) { return _mm512_cvtepi8_epi16(_mm512_castsi512_si256(m)); }
    static type widen_hi(type m) { return _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(m, 1)); }

#elif defined(DESCRATCH_AVX2)

struct V {
    typedef __m256i type;
    static constexpr int size = 32;
    static type load(const void *p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
    static void store(void *p, type a) { _mm256_storeu_si256(static_cast<__m256i *>(p), a); }
    static type zero() { return _mm256_setzero_si256(); }
    static type set1(int a) { return _mm256_set1_epi8(static_cast<char>(a)); }
    static type subs(type a, type b) { return _mm256_subs_epu8(a, b); }
    static type min(type a, type b) { return _mm256_min_epu8(a, b); }
    static type or_(type a, type b) { return _mm256_or_si256(a, b); }
    static type and_(type a, type b) { return _mm256_and_si256(a, b); }
    static type andnot(type a, type b) { return _mm256_andnot_si256(a, b); }
    static type eq(type a, type b) { return _mm256_cmpeq_epi8(a, b); }
    static type select(type m, type a, type b) { return _mm256_blendv_epi8(b, a, m); }
    static bool any(type a) { return !_mm256_testz_si256(a, a); }
    static int find(type m) {
        uint32_t bits = static_cast<uint32_t>(_mm256_movemask_epi8(m));
        return bits ? lowest_bit(bits) : size;
    }
    static type lo16(type a) { return _mm256_unpacklo_epi8(a, zero()); }
    static type hi16(type a) { return _mm256_unpackhi_epi8(a, zero()); }
    static type add16(type a, type b) { return _mm256_add_epi16(a, b); }
    static type gt16(type a, type b) { return _mm256_cmpgt_epi16(a, b); }
    static type pack16(type a, type b) { return _mm256_packs_epi16(a, b); }
    static type set1_16(int a) { return _mm256_set1_epi16(static_cast<short>(a)); }
    static type subs16(type a, type b) { return _mm256_subs_epu16(a, b); }
    static type min16(type a, type b) { return _mm256_min_epu16(a, b); }
    static type eq16(type a, type b) { return _mm256_cmpeq_epi16(a, b); }
    static type lo32(type a) { return _mm256_unpacklo_epi16(a, zero()); }
    static type hi32(type a) { return _mm256_unpackhi_epi16(a, zero()); }
    static type add32(type a, type b) { return _mm256_add_epi32(a, b); }
    static type pack32(type a, type b) { return _mm256_packs_epi32(a, b); }
    static type gt32(type a, type b) { return _mm256_cmpgt_epi32(a, b); }
    static type pack_mask(type a, type b) { return _mm256_permute4x64_epi64(pack16(a, b), 0xD8); }
    static type widen_lo(type m) { return _mm256_cvtepi8_epi16(_mm256_castsi256_si128(m)); }
    static type widen_hi(type m) { return _mm256_cvtepi8_epi16(_mm256_extracti128_si256(m, 1)); }

#else

struct V {
    typedef __m128i type;
    static constexpr int size = 16;
    static type load(const void *p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }
    static void store(void *p, type a) { _mm_storeu_si128(static_cast<__m128i *>(p), a); }
    static type zero() { return _mm_setzero_si128(); }
    static type set1(int a) { return _mm_set1_epi8(static_cast<char>(a)); }
    static type subs(type a, type b) { return _mm_subs_epu8(a, b); }
    static type min(type a, type b) { return _mm_min_epu8(a, b); }
    static type or_(type a, type b) { return _mm_or_si128(a, b); }
    static type and_(type a, type b) { return _mm_and_si128(a, b); }
    static type andnot(type a, type b) { return _mm_andnot_si128(a, b); }
    static type eq(type a, type b) { return _mm_cmpeq_epi8(a, b); }
    static type select(type m, type a, type b) { return or_(and_(m, a), andnot(m, b)); }
    static bool any(type a) { return _mm_movemask_epi8(eq(a, zero())) != 0xFFFF; }
    static int find(type m) {
        uint32_t bits = static_cast<uint32_t>(_mm_movemask_epi8(m));
        return bits ? lowest_bit(bits) : size;
    }
    static type lo16(type a) { return _mm_unpacklo_epi8(a, zero()); }
    static type hi16(type a) { return _mm_unpackhi_epi8(a, zero()); }
    static type add16(type a, type b) { return _mm_add_epi16(a, b); }
    static type gt16(type a, type b) { return _mm_cmpgt_epi16(a, b); }
    static type pack16(type a, type b) { return _mm_packs_epi16(a, b); }
    static type set1_16(int a) { return _mm_set1_epi16(static_cast<short>(a)); }
    static type subs16(type a, type b) { return _mm_subs_epu16(a, b); }
    static type min16(type a, type b) { return _mm_sub_epi16(a, _mm_subs_epu16(a, b)); }
    static type eq16(type a, type b) { return _mm_cmpeq_epi16(a, b); }
    static type lo32(type a) { return _mm_unpacklo_epi16(a, zero()); }
    static type hi32(type a) { return _mm_unpackhi_epi16(a, zero()); }
    static type add32(type a, type b) { return _mm_add_epi32(a, b); }
    static type pack32(type a, type b) { return _mm_packs_epi32(a, b); }
    static type gt32(type a, type b) { return _mm_cmpgt_epi32(a, b); }
    static type pack_mask(type a, type b) { return pack16(a, b); }
    static type widen_lo(type m) { return _mm_unpacklo_epi8(m, m); }
    static type widen_hi(type m) { return _mm_unpackhi_epi8(m, m); }

#endif

    // mask of 2 * (a + b) > c + d + e + f, or < if less is set
    template<bool less>
    static type sharp(type a, type b, type c, type d, type e, type f) {
        type l0 = add16(lo16(a), lo16(b)), h0 = add16(hi16(a), hi16(b));
        type l1 = add16(add16(lo16(c), lo16(d)), add16(lo16(e), lo16(f)));
        type h1 = add16(add16(hi16(c), hi16(d)), add16(hi16(e), hi16(f)));
        l0 = add16(l0, l0);
        h0 = add16(h0, h0);
        return less ? pack16(gt16(l1, l0), gt16(h1, h0)) : pack16(gt16(l0, l1), gt16(h0, h1));
    }
    template<bool less>
    static type sharp16(type a, type b, type c, type d, type e, type f) {
        type l0 = add32(lo32(a), lo32(b)), h0 = add32(hi32(a), hi32(b));
        type l1 = add32(add32(lo32(c), lo32(d)), add32(lo32(e), lo32(f)));
        type h1 = add32(add32(hi32(c), hi32(d)), add32(hi32(e), hi32(f)));
        l0 = add32(l0, l0);
        h0 = add32(h0, h0);
        return less ? pack32(gt32(l1, l0), gt32(h1, h0)) : pack32(gt32(l0, l1), gt32(h0, h1));
    }
};

} // namespace

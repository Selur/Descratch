// Compares every instruction set the CPU supports with the C code, stage by stage, on random and scratched pictures.
#include "../src/kernels.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(1);

static int rnd(int lo, int hi) {
    return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

// smooth background, noise and slightly inclined scratches; every eighth picture is pure noise
static void fill(std::vector<BYTE> &v, int pitch, int w, int h, int kind) {
    const int noise = kind == 0 ? 255 : rnd(0, 12);
    const int base = rnd(0, 255), step = rnd(-2, 2);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int p = base + x * step / 4 + rnd(-noise, noise);
            v[y * pitch + x] = static_cast<BYTE>(p < 0 ? 0 : (p > 255 ? 255 : p));
        }
    for (int n = kind == 0 ? 0 : w / 8; n > 0; n--) {
        const int x0 = rnd(0, w - 1), y0 = rnd(0, h - 1), y1 = rnd(y0, h - 1), width = rnd(1, 15), depth = rnd(-60, 60), slope = rnd(-10, 10);
        for (int y = y0; y <= y1; y++) {
            if (rnd(0, 9) == 0)
                continue;
            for (int i = 0; i < width; i++) {
                const int x = x0 + i + (y - y0) * slope / 100;
                if (x < 0 || x >= w)
                    continue;
                const int p = v[y * pitch + x] + depth;
                v[y * pitch + x] = static_cast<BYTE>(p < 0 ? 0 : (p > 255 ? 255 : p));
            }
        }
    }
}

struct Case {
    int w, h, maxwidth, minwidth, border, maxgap, minlen, maxlen, keep, mindif, asym;
    float maxangle;
};

struct Result {
    std::vector<BYTE> map[4], mark, out;
};

// All stages on one picture, with the scratch map after each of them. mindif and asym of the case are on the 8 bit scale.
static Result run(const DeScratchKernels &k, const Case &c, const std::vector<BYTE> &src, const std::vector<BYTE> &blur,
    int src_pitch, int blur_pitch, int dest_pitch, int bits) {
    const PixelKernels &p = bits > 8 ? k.pixel16 : k.pixel8;
    const int peak = (1 << bits) - 1, mindif = c.mindif * (1 << (bits - 8)), asym = c.asym * (1 << (bits - 8));
    Result r;
    std::vector<BYTE> d(c.w * c.h + SCRATCHDATA_PADDING, SD_EXTREM);
    r.out.assign(dest_pitch * c.h, 77);
    r.mark = r.out;
    p.get_extrems(blur.data(), blur_pitch, c.w, c.h, d.data(), mindif, asym, c.maxwidth);
    r.map[0] = d;
    if (c.minwidth > 1)
        p.remove_min_extrems(blur.data(), blur_pitch, c.w, c.h, d.data(), mindif, asym, c.minwidth - 2);
    r.map[1] = d;
    k.close_gaps(d.data(), c.w, c.h, c.maxgap);
    r.map[2] = d;
    k.test_scratches(d.data(), c.w, c.h, c.maxwidth, c.minlen, c.maxlen, c.maxangle);
    r.map[3] = d;
    p.mark_scratches(r.mark.data(), dest_pitch, c.w, c.h, d.data(), SD_GOOD, peak);
    p.mark_scratches(r.mark.data(), dest_pitch, c.w, c.h, d.data(), SD_REJECT, 127 << (bits - 8));
    p.remove_scratches(src.data(), src_pitch, r.out.data(), dest_pitch, blur.data(), blur_pitch, c.w, c.h, d.data(), c.maxwidth, c.keep, c.border, peak);
    return r;
}

static const char *difference(const Result &a, const Result &b) {
    static const char *const stages[] = { "get_extrems", "remove_min_extrems", "close_gaps", "test_scratches" };
    for (int i = 0; i < 4; i++)
        if (a.map[i] != b.map[i])
            return stages[i];
    return a.mark != b.mark ? "mark_scratches" : (a.out != b.out ? "remove_scratches" : nullptr);
}

// 8 bit picture to more bits, with noise in the new bits if fine is set
static std::vector<BYTE> widen(const std::vector<BYTE> &v, int bits, bool fine) {
    std::vector<BYTE> r(v.size() * 2);
    uint16_t *p = reinterpret_cast<uint16_t *>(r.data());
    for (size_t i = 0; i < v.size(); i++)
        p[i] = static_cast<uint16_t>((v[i] << (bits - 8)) + (fine ? rnd(0, (1 << (bits - 8)) - 1) : 0));
    return r;
}

int main() {
    const DeScratchKernels *tables[5] = {};
    for (int opt = 0; opt <= 4; opt++) {
        if (select_kernels(opt, &tables[opt])) {
            tables[opt] = nullptr;
            printf("opt=%d: not supported here\n", opt);
        }
    }
    int bad[5][2] = {}, bad_scale = 0, failures = 0;
    long long good[2] = {}, extrema[2] = {};
    for (int i = 0; i < 4000; i++) {
        Case c;
        c.maxwidth = 1 + 2 * rnd(0, 7);
        c.border = rnd(0, 5);
        c.w = rnd(c.maxwidth + 3, i % 4 ? 90 : 300);
        c.h = rnd(1, 70);
        c.mindif = (i & 1 ? 1 : -1) * (i % 16 == 1 ? rnd(200, 255) : rnd(1, 20));
        c.asym = i % 16 == 2 ? rnd(200, 255) : rnd(0, 60);
        c.minwidth = 1 + 2 * rnd(0, c.maxwidth / 2);
        c.maxgap = i % 5 ? rnd(0, 6) : rnd(0, 255);
        c.minlen = rnd(1, 30);
        c.maxlen = rnd(20, 100);
        c.keep = rnd(0, 100);
        c.maxangle = static_cast<float>(rnd(0, 900)) / 10;
        const int src_pitch = c.w + rnd(0, 9), blur_pitch = c.w + rnd(0, 9), dest_pitch = c.w + rnd(0, 9), bits = rnd(9, 16);
        // exactly as large as documented, so that address sanitizers see any excess read
        std::vector<BYTE> src(src_pitch * c.h), blur(blur_pitch * c.h);
        fill(blur, blur_pitch, c.w, c.h, i % 8);
        for (int y = 0; y < c.h; y++)
            for (int x = 0; x < c.w; x++)
                src[y * src_pitch + x] = static_cast<BYTE>(blur[y * blur_pitch + x] + rnd(0, 3));
        const std::vector<BYTE> src16 = widen(src, bits, true), blur16 = widen(blur, bits, true);

        const Result ref8 = run(*tables[0], c, src, blur, src_pitch, blur_pitch, dest_pitch, 8);
        const Result ref16 = run(*tables[0], c, src16, blur16, 2 * src_pitch, 2 * blur_pitch, 2 * dest_pitch, bits);
        for (int n = 0; n < c.w * c.h; n++) {
            extrema[0] += ref8.map[0][n] == SD_EXTREM;
            extrema[1] += ref16.map[0][n] == SD_EXTREM;
            good[0] += ref8.map[3][n] == SD_GOOD;
            good[1] += ref16.map[3][n] == SD_GOOD;
        }
        for (int opt = 1; opt <= 4; opt++) {
            if (!tables[opt])
                continue;
            for (int deep = 0; deep < 2; deep++) {
                const Result r = deep ? run(*tables[opt], c, src16, blur16, 2 * src_pitch, 2 * blur_pitch, 2 * dest_pitch, bits)
                                      : run(*tables[opt], c, src, blur, src_pitch, blur_pitch, dest_pitch, 8);
                const char *stage = difference(deep ? ref16 : ref8, r);
                if (stage && ++bad[opt][deep] <= 5)
                    printf("opt=%d (%s): %s differs, picture %d (%dx%d, %d bit)\n", opt, tables[opt]->name, stage, i, c.w, c.h, deep ? bits : 8);
            }
        }

        // the 8 bit picture multiplied to more bits: same scratches, same result except for rounding
        const Result s = run(*tables[0], c, widen(src, bits, false), widen(blur, bits, false), 2 * src_pitch, 2 * blur_pitch, 2 * dest_pitch, bits);
        bool same = true;
        for (int n = 0; n < 4; n++)
            same = same && s.map[n] == ref8.map[n];
        const uint16_t *out = reinterpret_cast<const uint16_t *>(s.out.data());
        for (int y = 0; y < c.h; y++)
            for (int x = 0; x < c.w; x++) {
                const int a = out[y * dest_pitch + x], b = ref8.out[y * dest_pitch + x];
                if (a == 77 * 256 + 77 && b == 77)
                    continue;       // not written
                const int diff = a - b * (1 << (bits - 8));
                same = same && diff > -(3 << (bits - 8)) && diff < (3 << (bits - 8));
            }
        if (!same && ++bad_scale <= 5)
            printf("C: %d bit result does not match 8 bit, picture %d (%dx%d)\n", bits, i, c.w, c.h);
    }
    for (int opt = 1; opt <= 4; opt++) {
        if (tables[opt])
            printf("opt=%d (%s): 8 bit %s, 9-16 bit %s\n", opt, tables[opt]->name, bad[opt][0] ? "DIFFERS" : "identical to C", bad[opt][1] ? "DIFFERS" : "identical to C");
        failures += bad[opt][0] + bad[opt][1];
    }
    printf("C: 9-16 bit %s 8 bit\n", bad_scale ? "DOES NOT MATCH" : "matches");
    printf("8 bit: %lld extrema, %lld scratch points; 9-16 bit: %lld, %lld\n", extrema[0], good[0], extrema[1], good[1]);
    return failures || bad_scale ? 1 : 0;
}

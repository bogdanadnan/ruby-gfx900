// Matvecs for gfx900 (Vega 10 / MI25: no v_dot4, no v_dot2): mv_gfx900.hip, built for that target only (G9_GFX900).
// Every result is bit-identical to mv.hip's kernel for the same matrix (mv9_ok_*, lm9_ok), for every number of columns.
#pragma once
#include "mv.h"
#include "device.h"
#include "dgraph.h"

namespace g9 {

constexpr int MV9_COLS = 24;       // columns a launch: the weights are read once for all of them
constexpr int MV9_JOBS = 5;
constexpr int MV9_K = 8192;

// scratch of one model instance (one stream): the activations unpacked for scalar loads, the split blocks' flags
struct Mv9Buf {
    DevBuf yf, fl, yl;
    uint32_t seq = 0;
    bool rel = false;   // a decode graph's pass: the launches count from seq0, its value at the pass's start, which is at mv9_step() too
    uint32_t seq0 = 0;
    DInt next() { ++seq; return rel ? DInt::rel((int) (seq - seq0)) : DInt((int) seq); }
    uint32_t pre = 0;   // tag of the q8_1 rows whose values are in yf already, put there by the kernel that made them (0: none)
    void alloc();
    static uint32_t tag(const void * y, int K, int nt) { const uint64_t a = (uintptr_t) y >> 8; return (uint32_t) (a ^ a >> 24 ^ (uint64_t) K << 11) << 8 | (uint32_t) nt | 0x80u; }
};
// yf: lines of 16 floats. For each block of 32 activations a line of the columns' scales (two past 16 columns), then two lines a column
// of their values, the first at float mv9_v0(lpb)
constexpr int mv9_lpb(int nt) { return (nt > 16 ? 2 : 1) + 2 * nt; }
constexpr int mv9_v0(int lpb) { return lpb & 1 ? 16 : 32; }

int * mv9_step(hipStream_t s);   // where the base of the launch numbers of a decode graph's pass is on s's card (waits for s)

// out[t][row] = W . column t, columns t0 .. nt - 1
struct Mv9Job { const DevMat * W; float * out; int64_t os; int t0; };
bool mv9_ok_q8(const DevMat & W);  // Q8_0, v4 layout, and mv_q8 adds its rows up in 8 partial sums (the same numbers)
bool mv9_ok_bf(const DevMat & W);  // BF16, the same
// nq Q8_0 matrices of one K on the q8_1 rows y (ys blocks apart) and nf BF16 matrices of one K on the fp32 rows x (xs floats
// apart) in one launch; nq + nf <= MV9_JOBS. parts 2: a row group's 8 partial sums over two blocks (0: the default)
void mv9(Mv9Buf & b, const Mv9Job * q, int nq, const void * y, int64_t ys, const Mv9Job * f, int nf, const float * x, int64_t xs, int nt,
         hipStream_t s, int parts = 0);

// the Q6_K lm head (K = 2048): its ROW rows repacked (lm9_pack: 64 n_rg rows, the same size), 1 to 16 columns a launch (more: two)
bool lm9_ok(const DevMat & W);
void lm9_pack(const uint8_t * src, uint8_t * dst, int64_t n_rg);
void lm9(Mv9Buf & b, const uint8_t * W, int64_t n_rg, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s);

} // namespace g9

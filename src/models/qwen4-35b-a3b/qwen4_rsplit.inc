// Two-card row split (G9_RSPLIT=a,b), included by qwen35.hip after tsplit.inc (inside namespace g9).
#include "qwen4_rsplit_kern.inc"

// shares TsComm::sum's buffers, flags and sequence numbers. From G9_RS_DMA KiB (default 128; 0: never) the halves move with
// the copy engine: a kernel writes host memory at a third of the link's rate
void TsComm::join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    nog[r] = true;
    const int step = (int) (TS_FLOATS / w);
    for (int o = 0; o < n; o += step) {
        const int m = std::min(step, n - o);
        const uint32_t q = ++seq[r];
        const int slot = q & 1, nb = std::max(1, std::min(TS_NB, (m * w + 2047) / 2048));
        int * fm = fl(r, r, slot), * fo = fl(r, r ^ 1, slot);
        static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
        const size_t by = (size_t) m * w * 4;
        if (dma && by >= dma) {
            const int * sp = (const int *) src + o * ss;
            int * dp = (int *) dst + o * ds, * out = (int *) stg[r], * in = out + TS_FLOATS;
            const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
            if (ss != w) { k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
            G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
            k_rs_join<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
            G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
            if (sp != dp + r * w) k_rs_copy<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
            k_rs_copy<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
            continue;
        }
        k_rs_join<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                     (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
    }
}

// layer il's FFN on xn_ (nt columns) -> t_, both cards; false: not applicable (nothing run)
bool Qwen35::q4_moe_rs(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    if (K != rs::KX || F != rs::FF || E != Q4_E || c.n_expert != rs::NE || !ws || nt > rs::CM) return false;
    auto ok = [](const DevMat & W, int64_t K_, int64_t N_, bool shared) {
        const ggml_type t = W.L.type;
        const int sb = t == GGML_TYPE_Q8_0 ? 64 : t == GGML_TYPE_Q6_K ? 512 : 256;
        return !W.L.row && (t == GGML_TYPE_Q8_0 || (!shared && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K))) && W.L.K == K_ &&
               W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / sb && W.L.n_rg == N_ / 64 && (!shared || W.L.n_mat == 1);
    };
    const bool fcol = Wd.L.K == F / 2;   // G9_RS_FFN_COL (tsplit.inc rs_fcol): half the columns, every row
    auto okd = [&](const DevMat & W) {
        if (!fcol) return ok(W, F, E / 2, false);
        if (W.L.type == GGML_TYPE_Q6_K)   // one 210-byte block a row: v4's tail layout only (53 words)
            return !W.L.row && W.L.K == F / 2 && W.L.N == E && W.L.nsb_full == 0 && W.L.rem == 1 && W.L.W_tail == 53 && W.L.n_rg == E / 64;
        return ok(W, F / 2, E, false);
    };
    if (!ok(Wg, E, F / 2, false) || !ok(Wu, E, F / 2, false) || !okd(Wd) || !ok(Sg, E, F, true) || !ok(Su, E, F, true) || !ok(Sd, F, E, true) ||
        Wg.L.type != Wu.L.type || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto * kern = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K> : nullptr;
    if (!kern) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    struct RouterB16 { const void * src; uint4 * d; int st; };   // st 1: exact, -1: not (or no memory), 0: not looked at
    static RouterB16 rb[16][64] = {};
    if (!rs_bar_.p) {   // this model's first call
        rs_bar_.alloc(rs::RS_BAR); G9_CK(hipMemsetAsync(rs_bar_.p, 0, rs::RS_BAR, st_));
        if (ts_dev_ < 16) for (RouterB16 & q : rb[ts_dev_]) q.st = 0;   // another model's copies: its weights may have had the same addresses
    }
    rs::FfnArgs A{};
    A.Wr = Vv(L(il, "ffn_gate_inp.weight")); A.ws = ws;
    // G9_RS_BF16=0: the router's FP32 rows. Else a BF16 copy of them (1 MB a layer and card, made at the layer's first call) if
    // every value is one; the router reads half as much
    static const bool rb16 = !getenv("G9_RS_BF16") || atoi(getenv("G9_RS_BF16")) != 0;
    if (rb16 && ts_dev_ < 16 && il < 64) {
        RouterB16 & q = rb[ts_dev_][il];
        if (!q.st || q.src != A.Wr) {
            q.src = A.Wr; q.st = -1; ++q4_rb_gen[ts_dev_];
            if (q.d || hipMalloc((void **) &q.d, (size_t) (rs::NE + 1) * Q4_E * 2 + 256) == hipSuccess) {
                int * bad = (int *) (q.d + (size_t) (rs::NE + 1) * (Q4_E / 8)), hb = 1;
                G9_CK(hipMemsetAsync(bad, 0, 4, st_));
                rs::k_bf16_pack<<<rs::NE + 1, 64, 0, st_>>>(A.Wr, ws, rs::NE, q.d, bad);
                G9_CK(hipStreamSynchronize(st_)); G9_CK(hipMemcpy(&hb, bad, 4, hipMemcpyDeviceToHost));
                q.st = hb ? -1 : 1;
                if (hb) { G9_CK(hipFree(q.d)); q.d = nullptr; }
            } else q.d = nullptr;
        }
        A.Wb = q.st == 1 ? q.d : nullptr;
    }
    A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
    // the kernel counts row groups over the whole matrix; the routed experts hold this rank's half only
    A.Wg = Wg.d - (size_t) r * (F / 128) * A.gr; A.Wu = Wu.d - (size_t) r * (F / 128) * A.gr;
    A.Wd = fcol ? Wd.d : Wd.d - (size_t) r * (E / 128) * A.dr; A.dcol = fcol;
    static const int ord = getenv("G9_RS_ORD") ? atoi(getenv("G9_RS_ORD")) : 1;
    A.ord = ord;
    A.Sg = Sg.mat(0); A.Su = Su.mat(0); A.Sd = Sd.mat(0);
    A.dbg_il = il;
    A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
    A.ids = msel_.as<int>(); A.wts = (float *) (A.ids + (size_t) mnb_ * K); A.sg = A.wts + (size_t) mnb_ * K;
    A.hq = (block_q8_1 *) mhq_.p; A.shq = (block_q8_1 *) q8b_.p; A.out = t_.as<float>();
    A.bar = rs_bar_.as<unsigned>(); A.card = r; A.two = 1;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.fm = C.rf[r][r]; A.fo = C.rf[r][r ^ 1]; A.err = C.derr[r]; A.lim = C.limit[r];
    A.scale = c.expert_weights_scale;
    if (hc_own_) { const int n0 = (nt + 1) / 2; A.oc0 = r ? n0 : 0; A.oc1 = r ? nt : n0; }   // k_ffm only (k_ffn swaps whole rows)
    static const bool shh = !getenv("G9_RS_SHH") || atoi(getenv("G9_RS_SHH")) != 0;   // one column: shared expert down on idle blocks
    static float * shx[16] = {};
    if (shh && nt == 1 && ts_dev_ < 16) {
        if (!shx[ts_dev_]) { G9_CK(hipMalloc((void **) &shx[ts_dev_], 64 * 64 * 4 + 64 * 4)); G9_CK(hipMemsetAsync(shx[ts_dev_], 0, 64 * 64 * 4 + 64 * 4, st_)); }
        A.shx = shx[ts_dev_]; A.shf = (unsigned *) (shx[ts_dev_] + 64 * 64);
    }
    // G9_FFN_TS=N (debug): per-phase ticks, printed every N launches (N < 2: 4000) for each column count separately
    static const bool ts_on = getenv("G9_FFN_TS") != nullptr;
    static const long ts_every = ts_on && atoi(getenv("G9_FFN_TS")) > 1 ? atoi(getenv("G9_FFN_TS")) : 4000;
    static unsigned long long * tsb[2][rs::CM + 1] = {};
    static long tsn[2][rs::CM + 1] = {};
    if (ts_on) {
        if (!tsb[r][nt]) { G9_CK(hipMalloc((void **) &tsb[r][nt], (64 * 16 + 1) * 8)); G9_CK(hipMemsetAsync(tsb[r][nt], 0, (64 * 16 + 1) * 8, st_)); }
        A.ts = tsb[r][nt];
    }
    static int rgn[16] = {};   // this card's blocks: the grid barrier (gbar) needs every block resident at once, so it cannot
                              // exceed the CU count (an MI25 has 64, a Vega 10 die of a V340 56: 64 blocks there wait out the 30 s
                              // watchdog on every barrier)
    if (ts_dev_ < 16 && !rgn[ts_dev_]) {
        int cu = 0;
        (void) hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, ts_dev_);
        int g = std::min(rs::RS_G, cu > 0 ? cu : rs::RS_G);
        g &= ~1;   // an even count: the pair flags take block b and b ^ 1
        rgn[ts_dev_] = std::max(2, g);
        fprintf(stderr, "g9: row split: %d blocks on card %d (%d CUs, %s)\n", rgn[ts_dev_], ts_dev_, cu,
                cu < rs::RS_G ? "the barrier needs them all resident" : "the full grid");
    }
    const int rblocks = ts_dev_ < 16 ? rgn[ts_dev_] : rs::RS_G;
    {   // the item rounds a block takes must fit k_ffn's LDS (rs::MR), or the kernel's arrays would overlap
        const int nit = (nt * rs::KX + nt) * (rs::FF / 128);   // gate + up items, two cards
        if ((nit + rblocks - 1) / rblocks > rs::MR)
            throw std::runtime_error("row split: " + std::to_string(nit) + " items over " + std::to_string(rblocks) +
                                     " blocks needs more than " + std::to_string(rs::MR) + " rounds (card compute units too few)");
    }
    // G9_RS_FFM=N: from N columns k_ffm (an expert several columns picked is read once), 0: k_ffn always. Same numbers.
    // k_ffm pairs its blocks over the 32 row groups (2 a group), so it wants the 64 blocks of a 64-CU card resident;
    // below that k_ffn runs instead: it is grid-independent, and at 56 blocks faster (64.9 vs 89.7 us a layer, both
    // bit-identical). G9_RS_FFM set explicitly overrides.
    static const int ffm = getenv("G9_RS_FFM") ? atoi(getenv("G9_RS_FFM")) : 1;
    const bool use_ffm = ffm > 0 && nt >= ffm && (getenv("G9_RS_FFM") || rblocks >= rs::RS_G);
#define G9_FFM_K(G_, D_) (nt == 1 ? rs::k_ffm<G_, D_, 1> : nt == 2 ? rs::k_ffm<G_, D_, 2> : rs::k_ffm<G_, D_, 3>)
    auto * kern2 = !fcol ? nullptr
                 : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? G9_FFM_K(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K)
                 : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
                 : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? G9_FFM_K(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
                 : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K) : nullptr;
#undef G9_FFM_K
    static float * fmb[16] = {};
    if (kern2 && use_ffm && ts_dev_ < 16) {
        constexpr size_t N = rs::CM, ny = N * 64 * rs::YR, nh = N * rs::KX * 8 * rs::YR, ns = N * 8 * rs::YR, nd = N * rs::KX * Q4_E, nsd = N * Q4_E;
        if (!fmb[ts_dev_]) G9_CK(hipMalloc((void **) &fmb[ts_dev_], (ny + nh + ns + nd + nsd) * 4));   // 2.1 MB
        rs::FfmBuf B;
        B.yp = (uint32_t *) fmb[ts_dev_]; B.hp = B.yp + ny; B.sp = B.hp + nh; B.dn = (float *) (B.sp + ns); B.sd = B.dn + nd;
        // one swap a call: seq2 + 1, so the two halves of the swap buffer still alternate (the other card may be reading the last)
        kern2<<<rblocks, rs::BT, 0, st_>>>(A, B, nt, q4g_gen(rs_gen_ + 1), C.sq<&Q4Step::seq2>(r, C.seq2[r]));
        rs_gen_ += 2; C.seq2[r] += 1;
    } else {
    kern<<<rblocks, rs::BT, 0, st_>>>(A, nt, q4g_gen(rs_gen_ + 1), C.sq<&Q4Step::seq2>(r, C.seq2[r] + 1));
    rs_gen_ += 3; C.seq2[r] += 2;
    }
    if (A.ts && ++tsn[r][nt] % ts_every == 0) {
        unsigned long long h[64 * 16 + 1];
        G9_CK(hipStreamSynchronize(st_));
        G9_CK(hipMemcpy(h, tsb[r][nt], sizeof h, hipMemcpyDeviceToHost));
        G9_CK(hipMemsetAsync(tsb[r][nt], 0, sizeof h, st_));
        int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
        const double us = 1e3 / khz;
        static const char * nm[16] = {"router", "gbar1", "route", "gbar2", "gu", "xswap1", "gbar3", "down", "shared", "xswap2", "gu.y", "gu.dot", "spin1", "spin2", "dn.y|shgu", "n"};
        std::string l;
        double tot0 = 0;
        for (int k = 0; k < 15; ++k) {
            if (!*nm[k]) continue;
            double mx = 0, sm = 0; int nb = 0;
            for (int bb = 0; bb < 64; ++bb) { if (!h[bb * 16 + 15]) continue; const double v = h[bb * 16 + k] * us / h[bb * 16 + 15]; mx = std::max(mx, v); sm += v; ++nb; }
            if (k != 12 && k != 13) tot0 += h[k] * us / std::max<unsigned long long>(1, h[15]);
            char c[96]; snprintf(c, 96, " %s %.1f/%.1f/%.1f", nm[k], h[k] * us / std::max<unsigned long long>(1, h[15]), nb ? sm / nb : 0, mx); l += c;
        }
        fprintf(stderr, "ffn-ts card %d nt %d, %llu calls (us: block0/mean/max):%s | block0 total %.1f | distinct experts %.2f\n", r, nt, h[15], l.c_str(), tot0,
                (double) h[64 * 16] / std::max<unsigned long long>(1, h[15]));
    }
    return true;
}

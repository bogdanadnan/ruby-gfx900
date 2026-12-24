// g9-mtptest MODEL.gguf MTP.gguf T0,T1,... [--ctx N] [--tok T] [--steps K]: the MTP draft layer's numbers, one prompt.
// Prefills the tokens (which writes the draft's KV rows for them), then runs K draft steps from the trunk's last h and
// prints each step's top-8 ids / logits. G9_NM_DBG_BIN + G9_NM_DBG_TAGS=mtp_hin,mtp_x,mtp_ao,mtp_res,mtp_routed,mtp_moe,mtp_h
// dumps the layer's tensors to compare with a reference.
#include "gguf_file.h"
#include "config.h"
#include "nemochonk.h"
#include "device.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

using namespace g9;

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) { fprintf(stderr, "usage: g9-mtptest MODEL.gguf MTP.gguf T0,T1,... [--ctx N] [--tok T] [--steps K]\n"); return 1; }
    int n_ctx = 4096, tok = -1, steps = 2;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--ctx")) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tok")) tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[++i]);
        else { fprintf(stderr, "g9-mtptest: bad arg %s\n", argv[i]); return 1; }
    }
    std::vector<int32_t> toks;
    for (const char * q = argv[3]; *q;) { toks.push_back(atoi(q)); const char * c = strchr(q, ','); if (!c) break; q = c + 1; }
    if (toks.empty()) { fprintf(stderr, "g9-mtptest: no tokens\n"); return 1; }
    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config(f);
    if (mc.arch != Arch::NEMOCHONK) { fprintf(stderr, "g9-mtptest: not a nemochonk model\n"); return 1; }
    NemochonkOptions o;
    o.n_ctx = n_ctx;
    o.mtp_path = argv[2];
    Nemochonk m(f, mc.nmc, o);
    m.reset();
    const int N = (int) toks.size();
    m.prefill(toks.data(), N, nullptr);
    G9_CK(hipStreamSynchronize(m.stream()));
    printf("g9-mtptest: %d tokens fed, draft rows primed, h now sum", N);
    {   // the trunk's h at the last position: the first draft step's input
        const float * h = m.mtp_h_now();
        std::vector<float> hh((size_t) mc.nmc.n_embd);
        G9_CK(hipMemcpy(hh.data(), h, hh.size() * 4, hipMemcpyDeviceToHost));
        double s = 0; for (float v : hh) s += v;
        printf(" %.7f\n", s);
    }
    if (getenv("G9_FWDN_TEST")) {   // N1: forward_n's columns against decode's rows, commit(a) against the state of a decodes
        const int P = 4, V = m.n_vocab();
        if ((int) toks.size() < P + 4) { fprintf(stderr, "fwdn test: need %d tokens\n", P + 4); return 1; }
        const size_t nb = m.state_bytes();
        std::vector<std::vector<char>> sref((size_t) P + 1, std::vector<char>(nb));
        std::vector<char> s0(nb), sa(nb);
        std::vector<float> ref((size_t) P * V), got((size_t) P * V);
        std::vector<StateRegion> rg = m.state_regions();
        auto perreg = [&](const std::vector<char> & x, const std::vector<char> & y, const char * tag) {
            size_t o = 0;
            int nreg = 0, nbad = 0;
            for (size_t i = 0; i < rg.size(); ++i) {
                int nd = 0; size_t fd = 0;
                for (size_t k = 0; k < rg[i].bytes; ++k) if (x[o + k] != y[o + k]) { if (!nd) fd = k; ++nd; }
                if (nd && nbad++ < 8) {
                    float vx = 0, vy = 0;
                    memcpy(&vx, &x[o + (fd & ~(size_t) 3)], 4); memcpy(&vy, &y[o + (fd & ~(size_t) 3)], 4);
                    printf("  %s region %zu of %zu: %d of %zu bytes differ, first at %zu: %.8g vs %.8g\n", tag, i, rg.size(), nd,
                           rg[i].bytes, fd, vx, vy);
                }
                o += rg[i].bytes; ++nreg;
            }
            printf("  %s: %d of %d regions differ\n", tag, nbad, nreg);
            return nbad;
        };
        int bad = 0;
        auto sync = [&] { G9_CK(hipStreamSynchronize(m.stream())); };
        auto ms_of = [&](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        int base = 3;
        m.reset();
        m.prefill(toks.data(), 3, nullptr, false);
        if (const char * w = getenv("G9_FWDN_WARM")) {   // advance the state so the verify runs at a longer context
            const int nw = atoi(w);
            for (int i = 0; i < nw; ++i) m.decode(toks[3 + (i % P)]);
            base = 3 + nw;
            m.set_n_past(base);
        }
        sync();
        m.state_save(s0.data());
        memcpy(sref[0].data(), s0.data(), nb);
        for (int i = 0; i < P; ++i) {   // the reference: P decodes
            m.decode(toks[3 + i]);
            m.logits_to_host(ref.data() + (size_t) i * V);
            m.state_save(sref[i + 1].data());
        }
        {   // the decodes' own time, a token each
            m.state_restore(s0.data()); m.set_n_past(base);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < P; ++i) m.decode(toks[3 + i]);
            sync();
            printf("fwdn decodes: %.1f ms for %d (%.2f a token)\n", ms_of(t0), P, ms_of(t0) / P);
        }
        for (int a = 1; a <= P; ++a) {
            m.state_restore(s0.data());
            m.set_n_past(base);
            auto t0 = std::chrono::steady_clock::now();
            m.forward_n(toks.data() + 3, P);
            sync();
            const double tfn = ms_of(t0);
            auto t1 = std::chrono::steady_clock::now();
            const float * rows = m.logits_rows(P);
            const double trows = ms_of(t1);
            if (a == 1) {
                for (int i = 0; i < P; ++i) memcpy(got.data() + (size_t) i * V, rows + (size_t) i * V, (size_t) V * 4);
                int nd = 0;
                double mx = 0;
                for (size_t i = 0; i < ref.size(); ++i)
                    if (memcmp(&ref[i], &got[i], 4) != 0) { ++nd; mx = std::max(mx, (double) fabs((double) ref[i] - (double) got[i])); }
                printf("fwdn rows vs decode: %d of %zu differ (max |d| %.3g)\n", nd, ref.size(), mx);
                for (int i = 0; i < P; ++i) {   // per row: which columns of the verify disagree
                    int n1 = 0;
                    size_t f1 = 0;
                    double m1 = 0;
                    for (int k = 0; k < V; ++k) {
                        const size_t o = (size_t) i * V + k;
                        if (memcmp(&ref[o], &got[o], 4) != 0) {
                            if (!n1) f1 = (size_t) k;
                            ++n1;
                            m1 = std::max(m1, (double) fabs((double) ref[o] - (double) got[o]));
                        }
                    }
                    if (n1) printf("  row %d: %d of %d differ, first at %zu, max |d| %.3g\n", i, n1, V, f1, m1);
                }
                if (nd) ++bad;
            }
            auto t2 = std::chrono::steady_clock::now();
            m.commit(a);
            sync();
            const double tc = ms_of(t2);
            m.state_save(sa.data());
            const int np = (int) m.n_past();
            int nd = 0; size_t fd = 0;
            for (size_t i = 0; i < nb; ++i) if (sa[i] != sref[a][i]) { if (!nd) fd = i; ++nd; }
            printf("fwdn P %d a %d: columns %.1f ms, rows %.1f ms, commit %.1f ms; n_past %d (want %d); state %d of %zu differ",
                   P, a, tfn, trows, tc, np, base + a, nd, nb);
            if (nd) printf(", first at %zu", fd);
            printf("; bar err %d\n", m.nm_bar_err());
            if (nd) { perreg(sa, sref[a], "state"); ++bad; }
            if (np != base + a) ++bad;
            fflush(stdout);
        }
        if (const char * sf = getenv("G9_FWDN_FLAKY")) {   // two runs of the same verify against each other: a race shows up
            const int reps = atoi(sf);
            std::vector<char> sb(nb);
            int nbad = 0;
            m.state_restore(s0.data());
            m.set_n_past(base);
            m.forward_n(toks.data() + 3, P);
            sync();
            m.state_save(sb.data());
            for (int it = 0; it < reps && nbad < 4; ++it) {
                m.state_restore(s0.data());
                m.set_n_past(base);
                m.forward_n(toks.data() + 3, P);
                sync();
                m.state_save(sa.data());
                int nd = 0;
                size_t fd = 0;
                for (size_t i = 0; i < nb; ++i) if (sa[i] != sb[i]) { if (!nd) fd = i; ++nd; }
                if (nd) {
                    printf("fwdn flaky it %d: %d of %zu differ, first at %zu\n", it, nd, nb, fd);
                    ++nbad; ++bad;
                } else memcpy(sb.data(), sa.data(), nb);
            }
            printf("fwdn flaky: %d of %d differ\n", nbad, reps);
            fflush(stdout);
        }
        if (const char * sr = getenv("G9_FWDN_STRESS")) {   // repeat verify + commit(a) looking for nondeterminism
            const int reps = atoi(sr);
            int nbad = 0;
            for (int it = 0; it < reps && nbad < 4; ++it) {
                const int a = 1 + (it % P);
                m.state_restore(s0.data());
                m.set_n_past(base);
                m.forward_n(toks.data() + 3, P);
                sync();
                {   // the pass's own state (the nt columns) against P decodes, before commit restores it
                    m.state_save(sa.data());
                    int nd = 0;
                    for (size_t i = 0; i < nb; ++i) if (sa[i] != sref[P][i]) ++nd;
                    if (nd) {
                        printf("fwdn stress it %d a %d: PASS state %d of %zu differ\n", it, a, nd, nb);
                        perreg(sa, sref[P], "pass");
                        ++nbad; ++bad;
                    }
                }
                m.commit(a);
                sync();
                m.state_save(sa.data());
                int nd = 0;
                for (size_t i = 0; i < nb; ++i) if (sa[i] != sref[a][i]) ++nd;
                if (nd) {
                    printf("fwdn stress it %d a %d: state %d of %zu differ\n", it, a, nd, nb);
                    perreg(sa, sref[a], "state");
                    ++nbad; ++bad;
                }
            }
            printf("fwdn stress: %d of %d bad\n", nbad, reps);
            fflush(stdout);
        }
        if (getenv("G9_FWDN_CHAIN")) {   // verify chunks one after the other, each committed by one token
            m.state_restore(s0.data());
            m.set_n_past(base);
            for (int c = 0; c < P; ++c) {
                m.forward_n(toks.data() + 3 + c, 2);
                sync();
                const float * rows = m.logits_rows(2);
                int nd = 0;
                for (int i = 0; i < V; ++i) if (memcmp(&ref[(size_t) c * V + i], &rows[i], 4) != 0) ++nd;
                printf("fwdn chain cycle %d: row0 %d of %d differ\n", c, nd, V);
                if (nd) ++bad;
                m.commit(1);
                sync();
            }
            m.state_save(sa.data());
            int nd = 0;
            for (size_t i = 0; i < nb; ++i) if (sa[i] != sref[P][i]) ++nd;
            printf("fwdn chain: state %d of %zu differ\n", nd, nb);
            if (nd) ++bad;
        }
        printf("fwdn test: %s\n", bad ? "FAILED" : "PASS");
        fflush(stdout);
        return bad ? 1 : 0;
    }
    if (getenv("G9_MTP_DEFER_TEST")) {   // G20: a deferred verify chunk + commit(a) against a plain chunk of the same a tokens
        const int P = 4;
        if ((int) toks.size() < P + 4) { fprintf(stderr, "defer test: need %d tokens\n", P + 4); return 1; }
        const size_t nb = m.state_bytes();
        std::vector<char> s0(nb), sa(nb), sb(nb);
        int bad = 0;
        for (int a = 1; a <= P; ++a) {
            printf("defer commit %d: ...\n", a);
            m.reset();
            m.prefill(toks.data(), 3, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            m.state_save(s0.data());
            const int n0 = (int) m.n_past();
            printf("  deferred chunk\n");
            m.prefill(toks.data() + 3, P, nullptr, false, false, true);   // state_defer: the state stays where it is
            printf("  commit %d\n", a);
            m.commit(a);                                                   // the accepted prefix advances it
            G9_CK(hipStreamSynchronize(m.stream()));
            m.state_save(sa.data());
            const int na = (int) m.n_past();
            printf("  reference chunk\n");
            m.state_restore(s0.data());                                    // the reference: a plain chunk of a tokens
            m.set_n_past(n0);
            m.prefill(toks.data() + 3, a, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            m.state_save(sb.data());
            const int nbr = (int) m.n_past();
            const bool eq = memcmp(sa.data(), sb.data(), nb) == 0;
            printf("defer commit %d: n_past %d vs %d (want %d), state %s\n", a, na, nbr, n0 + a, eq ? "IDENTICAL" : "DIFFERS");
            if (!eq) {
                for (size_t i = 0; i < nb; ++i)
                    if (sa[i] != sb[i]) { printf("  first diff at byte %zu of %zu\n", i, nb); break; }
                double mx = 0; int nf = 0;
                for (size_t i = 0; i + 4 <= nb; i += 4) {
                    float x = 0, y = 0; memcpy(&x, &sa[i], 4); memcpy(&y, &sb[i], 4);
                    if (memcmp(&x, &y, 4) != 0) { ++nf; mx = std::max(mx, (double) fabs((double) x - (double) y)); }
                }
                printf("  %d floats differ, max |d| %.6g\n", nf, mx);
                std::vector<StateRegion> rg = m.state_regions();
                size_t o = 0; int nbad = 0;
                for (size_t i = 0; i < rg.size(); ++i) {
                    int nd = 0; size_t fd = 0;
                    for (size_t k = 0; k < rg[i].bytes; ++k) if (sa[o + k] != sb[o + k]) { if (!nd) fd = k; ++nd; }
                    if (nd && nbad++ < 12) {
                        float x = 0, y = 0;
                        memcpy(&x, &sa[o + (fd & ~(size_t) 3)], 4); memcpy(&y, &sb[o + (fd & ~(size_t) 3)], 4);
                        printf("    region %zu of %zu (%zu bytes): %d differ, first at %zu: %.8g vs %.8g\n", i, rg.size(),
                               rg[i].bytes, nd, fd, x, y);
                    }
                    o += rg[i].bytes;
                }
                printf("    %d of %zu regions differ\n", nbad, rg.size());
            }
            if (!eq || na != n0 + a || nbr != n0 + a) ++bad;
            fflush(stdout);
        }
        printf("defer test: %s\n", bad ? "FAILED" : "PASS");
        fflush(stdout);
        return bad ? 1 : 0;
    }
    if (getenv("G9_MTP_BENCH")) {   // the chunk path's cost against P, then decode and the draft's own step
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::vector<int> ps = {1, 2, 4, 8, 16, 32, 64, 128, 512};
        if (const char * e = getenv("G9_MTT_PS")) {   // a P list of its own (a quick run)
            ps.clear();
            for (const char * q = e; *q;) { ps.push_back(atoi(q)); const char * c = strchr(q, ','); if (!c) break; q = c + 1; }
        }
        for (int P : ps) {
            if (P > n_ctx - 8) continue;
            std::vector<int32_t> w((size_t) P, 1000);
            m.reset();
            m.prefill(w.data(), P, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            const auto a0 = std::chrono::steady_clock::now();
            m.reset();
            m.prefill(w.data(), P, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double t = ms(a0, std::chrono::steady_clock::now());
            printf("bench prefill P %4d: %7.1f ms (%.2f ms/token)\n", P, t, t / P);
            fflush(stdout);
        }
        {   // the decode path, a token a step
            m.reset();
            m.prefill(toks.data(), (int) toks.size(), nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            const auto a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.decode(toks[i % toks.size()]);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double t = ms(a0, std::chrono::steady_clock::now());
            printf("bench decode: %.2f ms/token\n", t / 20);
            fflush(stdout);
        }
        {   // the readbacks the cycle makes: the draft's top-1 a step, the logits row
            int32_t id = 0; float val = 0;
            auto a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.topk_to_host(1, &id, &val);
            printf("bench topk_to_host(1): %.2f ms\n", ms(a0, std::chrono::steady_clock::now()) / 20);
            std::vector<float> row((size_t) m.n_vocab());
            a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.logits_to_host(row.data());
            printf("bench logits_to_host: %.2f ms\n", ms(a0, std::chrono::steady_clock::now()) / 20);
            fflush(stdout);
        }
        {   // the draft layer's step (no head), then with the head
            m.reset();
            m.prefill(toks.data(), (int) toks.size(), nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            auto a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.mtp_step(toks[i % toks.size()], (int) toks.size() + i, 0, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            double t = ms(a0, std::chrono::steady_clock::now());
            printf("bench draft step (no head): %.2f ms\n", t / 20);
            fflush(stdout);
            a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.mtp_step(toks[i % toks.size()], (int) toks.size() + i, 0, true);
            G9_CK(hipStreamSynchronize(m.stream()));
            t = ms(a0, std::chrono::steady_clock::now());
            printf("bench draft step (head): %.2f ms\n", t / 20);
            fflush(stdout);
            for (int k : {1, 4, 8}) {
                m.prefill(toks.data(), 8, nullptr, false);
                G9_CK(hipStreamSynchronize(m.stream()));
                a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 5; ++i) m.mtp_rows(k);
                printf("bench mtp_rows %d: %.1f ms\n", k, ms(a0, std::chrono::steady_clock::now()) / 5);
                fflush(stdout);
            }
            void * snap = nullptr;
            G9_CK(hipHostMalloc(&snap, m.state_bytes(), hipHostMallocDefault));
            a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) m.state_save(snap);
            const double tsave = ms(a0, std::chrono::steady_clock::now()) / 5;
            a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) m.state_restore(snap);
            printf("bench state_save %.1f ms, restore %.1f ms (%.0f MB)\n", tsave,
                   ms(a0, std::chrono::steady_clock::now()) / 5, m.state_bytes() / 1048576.0);
            fflush(stdout);
            (void) hipHostFree(snap);
        }
        std::vector<int> pv = {1, 4, 8};
        if (const char * e = getenv("G9_MTT_PV")) {
            pv.clear();
            for (const char * q = e; *q;) { pv.push_back(atoi(q)); const char * c = strchr(q, ','); if (!c) break; q = c + 1; }
        }
        for (int P : pv) {   // where a small chunk's time is: the host's enqueue, or the card's work
            std::vector<int32_t> w(P, 1000);
            m.reset(); m.prefill(w.data(), P, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            double th = 0, tt = 0;
            for (int i = 0; i < 3; ++i) {
                m.reset();
                const auto a0 = std::chrono::steady_clock::now();
                m.prefill(w.data(), P, nullptr, false);
                const auto a1 = std::chrono::steady_clock::now();
                G9_CK(hipStreamSynchronize(m.stream()));
                const auto a2 = std::chrono::steady_clock::now();
                th += ms(a0, a1); tt += ms(a0, a2);
            }
            printf("bench enqueue P %d: host %.1f ms, whole %.1f ms\n", P, th / 3, tt / 3);
            fflush(stdout);
            // the MTP verify's chunk as the server runs it: state_defer + commit(P) (G20/G21)
            m.reset(); m.prefill(w.data(), P, nullptr, false, false, true); m.commit(P);
            G9_CK(hipStreamSynchronize(m.stream()));
            double vh = 0, vt = 0, vtail = 0, vcm = 0;
            for (int i = 0; i < 5; ++i) {
                m.reset();
                const auto a0 = std::chrono::steady_clock::now();
                m.prefill(w.data(), P, nullptr, false, false, true);
                const auto a1 = std::chrono::steady_clock::now();
                G9_CK(hipStreamSynchronize(m.stream()));
                const auto a2 = std::chrono::steady_clock::now();
                m.commit(P);
                G9_CK(hipStreamSynchronize(m.stream()));
                const auto a3 = std::chrono::steady_clock::now();
                vh += ms(a0, a1); vtail += ms(a1, a2); vcm += ms(a2, a3); vt += ms(a0, a3);
            }
            printf("bench verify P %d (defer + commit): host %.1f ms, its GPU tail %.1f, commit %.1f, whole %.1f ms\n", P, vh / 5,
                   vtail / 5, vcm / 5, vt / 5);
            {   // G22: the sums' share (cycles at the card's wall clock)
                unsigned long long st[4];
                m.nm_sum_stats(st);
                int khz = 0;
                G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
                const double us = 1e3 / (double) (khz > 0 ? khz : 100000);
                printf("  sums: %llu kernels, wait %.1f ms, to-after-wait %.1f ms, whole kernel %.1f ms (over 5 chunks)\n", st[0],
                       st[1] * us / 1e3, st[2] * us / 1e3, st[3] * us / 1e3);
            }
            fflush(stdout);
        }
        {   // the snapshot in the engine's own VRAM, and the head skip / draft vocab of the cycle
            m.reset();
            m.prefill(toks.data(), 8, nullptr, false);
            G9_CK(hipStreamSynchronize(m.stream()));
            auto a0 = std::chrono::steady_clock::now();
            std::vector<int32_t> w4(4, 1000);
            for (int hd : {1, 0}) {
                m.reset(); m.prefill(w4.data(), 4, nullptr, false, hd != 0);
                G9_CK(hipStreamSynchronize(m.stream()));
                a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 3; ++i) {
                    m.reset(); m.prefill(w4.data(), 4, nullptr, false, hd != 0);
                    G9_CK(hipStreamSynchronize(m.stream()));
                }
                printf("bench prefill P 4 (head %d): %.1f ms\n", hd, ms(a0, std::chrono::steady_clock::now()) / 3);
                fflush(stdout);
            }
            int32_t id = 0; float val = 0;
            a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) m.mtp_topk(1, &id, &val);
            printf("bench mtp_topk(1) full vocab: %.2f ms\n", ms(a0, std::chrono::steady_clock::now()) / 20);
            fflush(stdout);
            for (int dv : {32768, 65536}) {
                m.set_mtp_vocab(dv);
                a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) m.mtp_step(toks[i % toks.size()], (int) toks.size() + i, 0, true);
                G9_CK(hipStreamSynchronize(m.stream()));
                const double td = ms(a0, std::chrono::steady_clock::now()) / 20;
                a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) m.mtp_topk(1, &id, &val);
                printf("bench draft vocab %d: step+head %.2f ms, mtp_topk(1) %.2f ms\n", dv, td,
                       ms(a0, std::chrono::steady_clock::now()) / 20);
                fflush(stdout);
            }
        }
        return 0;
    }
    if (tok < 0) tok = toks[0];
    int32_t ids[8]; float vals[8];
    for (int k = 0; k < steps; ++k) {
        const float * h = m.mtp_step(tok, N + k, k == 0 ? 0 : 1, true);
        m.topk_to_host(8, ids, vals);
        std::vector<float> hh((size_t) mc.nmc.n_embd);
        G9_CK(hipMemcpy(hh.data(), h, hh.size() * 4, hipMemcpyDeviceToHost));
        double s = 0; for (float v : hh) s += v;
        printf("step %d (pos %d, tok %d): h sum %.7f, logits top8:", k, N + k, tok, s);
        for (int i = 0; i < 8; ++i) printf(" %d:%.4f", ids[i], vals[i]);
        printf("\n");
        fflush(stdout);
        tok = ids[0];
    }
    return 0;
}

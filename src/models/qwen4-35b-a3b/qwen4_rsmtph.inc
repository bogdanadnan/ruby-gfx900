// qwen4_rsmtph.inc (included by qwen35.hip after qwen4_rsplit.inc, inside namespace g9): the Qwen4 MTP draft head's input h on
// the two-card row split (G9_RSPLIT) without the cross-card exchange. Switch G9_RS_MTP_H, default 0 (off): q4_mtp takes ts_h as
// before, nothing below runs. Not G9_RS_MTP (tsplit.inc rs_mtp: the Q8_0 head's experts and attn_output cut by rows), which is
// a separate choice and stays as it is. Port of upstream 4f85fcb's part 1 (rsm::Tag, k_rs_mtp_h); its part 2 (the head's experts)
// is G9_RS_MTP here already.
// Wave 10, two MI25s (G9_RS_P2P=2): MTP auto decode 205.0 -> 205.6 tok/s, within run-to-run noise; drafts bit-identical (same
// accept histogram, check-n 8/8). Kept off: the exchange it skips is already cheap with P2P.
//
// ts_h sends rank 0's rows to rank 1 through TsComm::sum (k_ts_sum / k_ts_suml): an exchange at the start of every draft step,
// so each card waits for the other before the step can start. When h is a row of the engine's own buffers
//   - hbuf_ (h_n(i) / h_dec(b): the trunk's final residual, written by q4_body, q4_body_pf and decode_batch), or
//   - mtph_ (mtp_h(): the head's own last residual, written by q4_mtp),
// rank 1 already holds the same bits in its own copy, so each rank reads its own and neither waits. Why the copies agree:
//   - the row split mirrors the residual: both cards run the same kernels on the same whole inputs, and every exchange
//     (TsComm::sum, rs_ksum, k_ffn's) adds the same two fp32 partials (a + b == b + a bit for bit);
//   - G9_HC_OWN (q4_body: each card keeps only its own columns of R from ple_layer on) ends before hbuf_ is written: hc_own_ is
//     cleared before the last layer's FFN (qwen4_host.inc, il == n_layer - 1), R's other-card columns cross (comm_->xch) before
//     the final mixer, then the final mixer runs on the whole R on both cards and k_q4g_copy / the memcpy copies it to hbuf_.
//     The Own guard clears hc_own_ again when q4_body returns, so q4_mtp (and its rs_ksum / k_ffn exchanges) never runs with it
//     set: mtph_ is written from a whole residual too;
//   - q4_body_pf runs whole() (the token halves cross) before it copies hres_ to hbuf_; decode_batch keeps R whole.
// k_rs_mtp_h writes h + 0.0f, which is what TsComm::sum forms from h and rank 1's zeroed copy (fadd with +0.0 is not folded
// without no-signed-zeros, and no file here builds with fast-math): -0 -> +0, every other value unchanged. The same bits as ts_h.
// Rows a caller assembled on rank 0 alone (hcat_, hpend_, a server's own buffers such as g9-server's S.hb) still take ts_h.
// Rank 0 decides from the caller's pointer before the fan-out (rs_mtp_tag), so both ranks take the same path and TsComm's
// sequence numbers stay in step. The draft step is not in a hipGraph (docs/dev/decode-graphs.md: slower as one), so no
// argument here is frozen; the verify graph (qwen4_graph.inc) is untouched.

static bool rs_mtp_h_on() {
    static const bool on = getenv("G9_RS_MTP_H") && atoi(getenv("G9_RS_MTP_H")) != 0;
    return on;
}

namespace rsmh {
// which engine buffer the h of the running fanned mtp() call is in: 0 hbuf_, 1 mtph_ (-1: none, ts_h). Rank 0 writes it before
// ts_run posts the job (the post's mutex orders the write before rank 1 reads it) and clears it after both ranks returned.
struct Tag { const TsComm * c = nullptr; int buf = -1; size_t off = 0; };
static Tag tag;
struct Scope { ~Scope() { tag = Tag{}; } };
} // namespace rsmh

// d = s + 0.0f: TsComm::sum's sum with a zero half (-0 -> +0 as there)
__global__ void __launch_bounds__(256) k_rs_mtp_h(const float * __restrict__ s, float * __restrict__ d, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) d[i] = s[i] + 0.0f;
}

// rank 0, before a fanned mtp(): which engine buffer h is in (null or not ours: clear)
void Qwen35::rs_mtp_tag(const float * h) {
    rsmh::tag = rsmh::Tag{};
    if (!h || !rs_ || !comm_ || ts_rank_ != 0 || !c_.qwen4 || !rs_mtp_h_on()) return;
    auto in = [&](const DevBuf & b) { const float * p = b.as<float>(); return b.p && h >= p && h < p + b.n / 4; };
    if (in(hbuf_)) rsmh::tag = rsmh::Tag{comm_, 0, (size_t) (h - hbuf_.as<float>())};
    else if (in(mtph_)) rsmh::tag = rsmh::Tag{comm_, 1, (size_t) (h - mtph_.as<float>())};
}

// q4_mtp's input rows: this rank's own copy when rank 0 tagged one (no exchange), else ts_h
const float * Qwen35::rs_mtp_hin(const float * h, size_t n) {
    const rsmh::Tag t = rsmh::tag;
    if (!comm_ || !rs_ || t.c != comm_ || t.buf < 0) return ts_h(h, n);
    // the bound must be the same number on both ranks, or one would enter TsComm::sum alone: hbuf_ and ts_hin_ are sized
    // from a rank's own pm_ before the two are made equal (the constructor's min), so not from b.n / ts_hin_.n but from the
    // equal pm_, which both allocations hold (hbuf_: max(NMAX, VMAX, BMAX, own pm_) rows; ts_hin_: max(NMAX, own pm_) rows);
    // q4_mtp has already refused n past max(NMAX, pm_) rows on both ranks. mtph_: one row on both.
    const size_t HW = (size_t) h_width(), cap = t.buf ? HW : (size_t) std::max<int>(NMAX, pm_) * HW;
    if (t.off + n > cap) return ts_h(h, n);
    const DevBuf & b = t.buf ? mtph_ : hbuf_;
    float * d = ts_hin_.as<float>();
    k_rs_mtp_h<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>(b.as<float>() + t.off, d, (int) n);
    return d;
}

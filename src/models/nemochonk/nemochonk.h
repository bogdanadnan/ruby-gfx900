// NemoChonk Nano 95B-A7B (arch "nemochonk") forward pass: decode only, one token at a time.
//   G9_SPLIT=d0,d1[,d2...]:K0[,K1...]        the layer split: a card a side (as glimmer)
//   G9_SPLIT=d0,d1;e0,e1[;...]:K0[,K1...]    the hybrid: a pair of cards a side. Every block's row matrices are split by
//       rows (a head, or half the rows) and their column matrices by the same half of the hidden dim, so each card holds
//       half the weights of its side's blocks; the block's output vector is one all-reduce over the pair's P2P link.
// The arithmetic is llama.cpp src/models/nemochonk.cpp (the KLD reference); NemochonkConfig (config.h) has the block.
// Attention: the lightning indexer selects the top idx_topk keys of every query once the context passes idx_topk
// (llama.cpp's own threshold: below it the selection is every key and the dense kernels run, bit for bit as before).
#pragma once
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "config.h"
#include "dgraph.h"
#include "gguf_file.h"
#include "model.h"
#include "mv.h"
#include "gemm.h"
#include "ckpt.h"

namespace g9 {

struct NemochonkOptions {
    int n_ctx = 4096;
    // the MTP head file (mtp-*.gguf): its draft layer blk.<n_layer>, the next-token head the trunk has no block for. The
    // layer runs on the home side's cards (where the trunk's h is); its embedding / output matrix are the trunk's own
    // (the head file's copies are the same bytes). Empty: no draft head.
    std::string mtp_path;
};

bool nemochonk_is_mat(const TensorInfo & t);   // the tensors Nemochonk uploads as matrices (Weights::load is_mat)

struct NmComm;

// one card: its share of the weights and its state
struct NmSlot {
    int dev = 0, side = 0, rank = 0;
    Weights w;
    std::vector<DevBuf> gv;                     // its GDP vectors: a layer's conv, alpha, beta, dt, a, norm (6 a layer)
    std::vector<DevBuf> kvk, kvv, ssm, convs;   // per layer of its side
    // G20 (the MTP verify): the deferred state's inputs, one a GDP layer: the chunk's post-conv packed rows [P][D], the
    // raw rows [P][D] (the conv window), the decays [P][H] and the betas [P][SR*H]. commit(a) advances the state by
    // the accepted prefix's tokens from them, so the verify chunk writes no state and no rerun is needed
    std::vector<DevBuf> gsv;
    // N1 (the decode-path verify): what commit(a) re-runs the recurrent layers from, a layer: per column the input xa
    // and the pre-conv packed qkv row (the mixer's inputs, written by the mixer itself); the state the columns start
    // from is the VRAM snapshot's (ssn/csn)
    std::vector<DevBuf> ksav;
    std::vector<DevBuf> ssn, csn;               // the verify's snapshot of ssm / convs (state_save_vram)
    std::vector<DevBuf> idxk;                   // per attention layer: the indexer keys, [kvr][idx_dim] f16
    std::vector<DevBuf> rt;                     // per layer: this rank's router rows as v4 BF16 (G4; G9_NM_RB16=0: none)
    DevBuf tsb;                                 // G16 (G9_NM_FTS): k_nm_ffn's per-phase wall clocks, 64 x 16 a layer
    NmComm * comm = nullptr;                    // the pair's all-reduce (nullptr: a one card side)
};

// a card's recorded decode graphs (G14); a replay does not run the host's side of the pass, so the counters the
// recording advanced are advanced here by the same amounts (a graph key: the decode pass's nt columns and variant)
struct NmGraphs {
    DGraphs dg;
    std::map<uint64_t, unsigned> bar_dk;   // k_nm_ffn / gdp_mix's barrier counter, a pass, a key
    std::map<uint64_t, uint32_t> seq_dk;   // the all-reduce sequence a recording issued, a key (G21's chunk graphs too)
};

// a slot's live state (one a rank: rank 0's thread and rank 1's each have their own, so both enqueue at once)
struct NmLive {
    int dev_ = 0, side_ = 0, rank_ = 0;
    hipStream_t st_ = nullptr;
    float * pin_ = nullptr;                  // the embedding row's pinned stage (E floats)
    hipEvent_t pin_ev_ = nullptr;
    float * xfer_ = nullptr;                 // the hop's pinned stage: (nside - 1) x 3 x E floats
    DevBuf streams_;                         // [3][E]
    DevBuf xa_, xb_, aq8_, bq8_;             // read results (E floats) and their q8_1
    DevBuf out_;                             // a sub-block's output (E floats)
    DevBuf qk_, kd_, vd_, ao_, ao8_;         // attention: q [heads * HD], k / v [HD], out [heads * HD] + q8
    DevBuf qkv_;                             // gdp: conv input / mixed [conv channels]
    DevBuf galpha_, gbeta_, gg_, gdp_, gdp8_;   // gdp: alpha [G], beta [steps * G], decay [G], out [G * VG] + q8
    DevBuf mid_, mid8_, sh_;                 // dense / shared expert up [ff] + q8, shared out [E]
    DevBuf part_;                            // a split-K matvec's partial rows
    DevBuf ou2_;                             // a MoE block's two partial outputs: routed [E], shared [E]
    DevBuf lat_, lat8_, up10_, up10_8_, dn10_, glat_;   // routed experts; glat_: the router logits then the latent
    DevBuf moe_logits_, moe_ids_, moe_w_, bar_;
    DevBuf embd_d_;
    DevBuf xf_, xf8_, logits_;
    DevBuf tkv_, tki_;                       // the top-K passes' candidates (values / ids)
    // the lightning indexer: the token's key (before its LayerNorm), the layer-normed query input and its q8_1, the
    // indexer query (idx_heads x idx_dim), the head weights, the scores against every key, the selected key ids
    DevBuf idxk1_, idxqn_, idxqn8_, idxq_, idxw_, idxs_, idxsel_, idxpart_;   // idxpart_: the selected attention's partials
};

// a slot's chunked-prefill scratch: P tokens of activations, row-major [P][n] (a token a row)
struct NmPf {
    int P = 0;
    DevBuf emb, streams_, xa_, xb_, out_, aq8_, bq8_, mid_, mid8_, mids_, mids8_, ou_, qk_, kd_, vd_, ao_, ao8_, gate_, qvec_, kvec_, vvec_, qkv_, galpha_,
        gbeta_, gg_, gdp_, gdp8_, lat_, lat8_, lat8r_, up10_, up10_8_, dn10_, glat_, moe_logits_, moe_ids_, moe_w_, logits_;
    DevBuf y16_;                                  // G15: the expert matvecs' y rows as fp16 (the MXFP4 fp16 dot)
    DevBuf it_, slots_, map_;                     // the MoE items of a layer: (expert, row) pairs, the slot table, the gather map
    DevBuf hstreams_;                             // the hop's fp16 copy of the chunk's streams (G10: the hop crosses as fp16)
    DevBuf idxkraw_, idxqn_, idxqn8_, idxq_, idxw_, idxs_, idxsel_;   // the chunk's indexer keys / queries / scores / picks
    int gq_ = 0;                                    // the score tile's queries (scores are gq_ x the key bound)
    std::vector<int32_t> h_it, h_slot, h_map, h_ids;   // their host side (the grouping of the chunk's routes)
    int ns_max = 0;                                  // the packed rows the buffers hold
    int hostP = 0;                                   // the chunk size the pinned staging holds
    double pfg_ms = 0, pfa_ms = 0;                   // the chunk's host time in Gemm::run / Gemm::attn (both ranks)
    int pfg_n = 0, pfa_n = 0;                        // their call counts
    double ph_g = 0, ph_s = 0, ph_c = 0;             // the all_logits head: GEMM calls, D2H sync, host row copies
    std::unique_ptr<Gemm> gemm;   // the dense matmuls of a chunk: fp16 dequant + rocBLAS (P > 8 columns)
    float * xfer = nullptr;   // host (pinned): the hop's stage, P x 3 x E floats (or half as many halves)
    float * hrow = nullptr;   // host (pinned): the chunk's embedding rows, P x E
    float * hl = nullptr;     // host (pinned): 8 logits rows (the head's blocks)
};

// the MTP draft head's scratch on a card of the home side: the layer's vectors, one token each (a draft step)
struct NmMtp {
    DevBuf e_, hh_, eh_, eh8_, x_, res_, h_, h8_;   // enorm / hnorm results, their concatenation, x, the residual, the layer's h
    DevBuf ht_, ht8_;                               // the trunk's h at the last position: the first draft step's input
    DevBuf hr_;                                     // the chunk's h rows (the prompt's draft rows, the verify's)
    DevBuf hq_, vd_;                                // the verify's h rows as q8_1, the head's rows for them
    DevBuf emb_;                                    // N4b: the chunk's embeddings (P rows), embedded once a chunk
    float * vh_ = nullptr;                          // host (pinned): the head's rows' stage
};
constexpr int NM_MTP_K = 8;                         // the verify's rows at most (drafts + 1)

class Nemochonk {
public:
    Nemochonk(const GGUFFile & f, const NemochonkConfig & c, const NemochonkOptions & o);
    ~Nemochonk();
    const NemochonkConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    hipStream_t stream() const;   // the current slot's stream (live_[0]'s on a thread that has run no pass yet)
    void reset();                            // empty sequence: zero the recurrent state, n_past 0
    // one token at n_past; returns device logits (a pair's head splits the vocabulary: use logits_to_host), n_past + 1
    const float * decode(int32_t token);
    // n tokens at n_past_ .. n_past_ + n - 1, committed, in balanced chunks of at most nm_pchunk() (G9_NM_PCHUNK,
    // default 512): the weight-reading products take the whole chunk at once (Gemm::run / run_multi at the chunk width,
    // the experts as mv_q8_items over the chunk's (token, expert) rows), the sequential parts a token at a time (the
    // attention's causal rows, the route, the GDP recurrence). all_logits (optional): n rows of n_vocab floats on the
    // host. Returns the device logits of the last token (a pair splits the vocabulary: logits_to_host / topk_to_host
    // have the row).
    // head false: no logits of the chunk's last token (the MTP verify reads them from mtp_rows; the draft's h rows are
    // still kept, mtp_chunk_h)
    // defer_state (the MTP verify): the recurrent state is NOT advanced by the chunk; commit(a) advances it by the first
    // a of its tokens (the accepted prefix), from the inputs the chunk saved (gsv). No snapshot, no rerun: the state the
    // chunk read is the state commit writes from
    const float * prefill(const int32_t * toks, int n, float * all_logits = nullptr, bool mtp_prime = true, bool head = true,
                          bool defer_state = false);
    // the accepted prefix of the last chunk (state_defer): the GDP state advances by a tokens, the conv window takes
    // their rows, n_past_ becomes the chunk's first position + a
    void commit(int a);
    void state_save_vram();
    void state_restore_vram();
    // N1: the verify as the decode pass, one column a token (1 .. NM_MTP_K): the columns are decode's own kernels, so
    // their rows and their state are decode's; the state the columns start from is snapshotted in VRAM (ssn/csn) and
    // commit(a) restores it and re-runs the accepted prefix's recurrent layers from the mixer's saved rows (ksav). The
    // columns' logits and output-normed h rows stay in logits_ / xf_ (logits_n(i), h_n(i))
    void forward_n(const int32_t * toks, int n);
    const float * h_n(int i) const;         // the n columns' output-normed h rows (the home side's rank 0 card)
    const float * logits_n(int i) const;    // its logit rows (this rank's half of the vocabulary)
    const float * logits_rows(int k);       // the k rows whole on the host (lrows_, as mtp_rows)
    // the k rows as their K largest each, merged over the pair's halves (a row's candidates, as topk_to_host's): what a
    // top-K sampler needs, instead of the whole rows (1 MB a rank)
    void logits_rows_topk(int k, int K, int32_t * ids, float * vals);
    void mtp_h_from_xf(int i);              // h_n(i) into ht_: the next cycle's first draft input
    // G22 diagnosis: the pair sums' cycles (kernels, the spins' wait, the kernels' own)
    void nm_sum_stats(unsigned long long * out) const;   // out[4]: kernels, wait cycles, to-after-wait, whole kernel
    int nm_bar_err();                        // the fused kernels' barrier error flags summed (a timed-out barrier leaves one)
    void logits_to_host(float * out) const;  // n_vocab floats, synchronous
    // the recurrent state of a sequence (the GDP layers' ssm and conv state, every card a region on its own stream):
    // the checkpoint of a prefix. The KV and the indexer keys are positional rows, restored by re-reading the prefix.
    std::vector<StateRegion> state_regions();
    void set_n_past(int n);                  // after a checkpoint's restore: the state holds n tokens
    // the K (1 .. 64) largest logits, largest first, the lower id on ties: a synchronous device top-K of each card's
    // half of the vocabulary and a merge of the halves (no 1 MB row copy)
    void topk_to_host(int K, int32_t * ids, float * vals) const;
    // ---- the MTP draft head (NemochonkOptions::mtp_path): the layer blk.<n_layer>, one token a step, on the home side
    bool mtp_on() const { return mtp_on_; }
    // h of the trunk's last token (after decode / prefill): the first draft step's input, on the home side's cards. The
    // trunk's head reads the vocabulary from this same vector, so the draft's layer starts where the model's own does.
    const float * mtp_h_now() const { return mtp_on_ ? mtp_b_[slot_of(home_side(), 0)].ht_.as<float>() : nullptr; }
    // one draft step: the token at position pos with either the trunk's h (hsrc 0: the cycle's first draft) or the
    // draft's own (hsrc 1: the rest); the draft's logits land in the home side's logits_ (topk_to_host / logits_to_host
    // read them). head false: the layer alone (the prompt's draft rows). Returns the draft's h.
    // hsrc: 0 the trunk's h at the last position (mtp_h_now), 1 the draft's own h (mtp_h), 2 + i row i of
    // mtp_chunk_h()'s h rows
    const float * mtp_step(int32_t token, int pos, int hsrc = 1, bool head = true);
    // N4: the draft layer over n pairs (1 .. NM_MTP_K): pair i = (the h of position pos0 + i - 1, the token at pos0 + i),
    // n columns of the draft layer in one pass (its own KV rows at pos0 .. pos0 + n - 1, its MoE over the columns).
    // hsrc: 0 mtp_h_now, 1 mtp_h, 2 + i row i of hr_ (a chunk's rows), -1 xf_ rows from hrow (the verify's h_n rows).
    // want_logits: the last pair's logits into logits_ (mtp_topk); mtp_h(): the last pair's h.
    // emb_off: the first row of NmMtp::emb_ to read the embeddings from, -1: embed toks on the host
    // kv_only: the draft's KV rows alone (the prompt's priming): no attention, no MoE, no h, no logits
    const float * mtp(int hsrc, int hrow, const int32_t * toks, int n, int pos0, bool want_logits, int emb_off = -1,
                      bool kv_only = false);
    const float * mtp_h() const;              // the draft's h after the last step (the home side's rank 0 card)
    // the last prefill chunk's h rows (the trunk's head read over its streams), n rows: the MTP verify keeps them, so the
    // first draft step after a partial accept starts from the accepted row's h (hsrc 2 + i)
    void mtp_chunk_h(int n);
    // row j of the last chunk's h rows as the next cycle's first draft input (ht_): a copy of the read rows, not a
    // second mtp_read_h over the chunk's streams
    void mtp_h_row(int j);
    // the trunk's logits for the last chunk's k rows (the MTP verify): k rows of n_vocab floats on the host (pinned). The
    // head runs as k-column matvecs (mv_q8): the same numbers as decode's, no dequantised copy of the vocabulary matrix
    const float * mtp_rows(int k);
    // the recurrent state's bytes (state_regions), and a snapshot to / from pinned host memory: the MTP verify feeds the
    // drafted tokens' whole chunk at once, so a rejected draft needs the state of the accepted prefix back (the KV and the
    // indexer rows are positional and simply rewritten)
    size_t state_bytes();
    void state_save(void * host);             // host: a pinned buffer of state_bytes()
    void state_restore(const void * host);
    // the same in VRAM (a card's own rows, a device copy on its stream: ~0.1 ms against 8 ms through host memory). The MTP
    // verify's snapshot: ordered on the card's streams before the chunk's kernels and after the previous cycle's
    // the draft head's vocabulary (NemochonkOptions::mtp_path): 0 the whole vocabulary, else only the first n ids are scored
    // (a row view of the output matrix, as Qwen4's mtp_vocab): the draft's head matvec is half of its step. mtp_topk is the
    // draft's top-K over the scored ids (the trunk's topk_to_host reads the trunk's logits)
    void set_mtp_vocab(int n);
    void mtp_topk(int K, int32_t * ids, float * vals) const;
    int mtp_vocab() const { return mtp_vocab_; }

private:
    NmLive & LV() const;                      // this thread's live state: its rank's current slot
    void set_live(int si);
    void pass(int32_t token);
    void pass_rank(int32_t token, int r);    // one rank's walk (rank 0 on the caller's thread, rank 1 on a worker)
    void pass_impl(const int32_t * toks, int n);
    void pass_n(const int32_t * toks, int n);              // N1: nt columns (1 .. NM_MTP_K) in one pass, decode's kernels
    void pass_rank_n(const int32_t * toks, int n, int r);
    bool nm_nt_possible(int base, int n) const;            // the nt pass's preconditions (fall back: one column a pass)
    int nm_ffn_sm(int nt) const;                           // k_nm_ffn's dynamic shared memory at nt columns
    void nm_seq_alloc();                     // the pass's bases: the barrier targets, the sequence numbers (both ranks)
    void nm_step_write(int s, int r);        // k_nm_step: the token's position and the pass's bases, on the card
    void nm_side_kernels(int s);             // a side's layers on this rank's card, and the head on the home side
    void nm_run_side(int s, int r);          // nm_side_kernels as a recorded graph (G14) when the shape has one
    uint64_t nm_graph_key(int si, int r) const;
    void head();                             // the head's kernels: the read, then this rank's rows of the output matrix
    // ---- prefill: a chunk of P tokens (see NmPf)
    int nm_pchunk() const;
    void nm_pf_alloc(int si, int P);
    void prefill_rank(const int32_t * toks, int P, int pos0, int r, float * all_out);
    void layer_pf(int il, int P);
    bool run_attn_pf(int il, int P);
    bool run_gdp_pf(int il, int P);
    void run_moe_pf(int il, int P);
    void write_hc_pf(int il, const char * mix, const char * wr, const float * upd, const float * upd2, int us, int P);
    bool pf_gemm(const DevMat & W, const float * x, int64_t xs, float * out, int64_t os, int P, int ng);
    bool pf_gemm_multi(const DevMat * const * W, int nw, const float * x, int64_t xs, float * const * out, const int64_t * os, int ng);
    void mv_pf(int il, const char * name, const float * x, const void * xq, float * out, int64_t os, int P, bool do_reduce,
               int64_t xs = -1, int64_t ysb = -1);
    void nm_idx_dec(int il);                 // the indexer's key / query for a decode token
    void nm_idx_pf(int il, int P);           // the indexer's keys (into the cache) and queries for a chunk
    void nm_idx_sel_pf(int il, int r0, int P);   // the top-idx_topk attention of chunk rows [r0, P)
    // a group of no-reduce matrices sharing K and x (q / k / v / gate): one Gemm::run_multi (one shape, one call)
    void mv_pf_multi(int il, const char * const * names, int nw, const float * x, const void * xq, float * const * out,
                     const int64_t * os, int P);
    void nm_pf_warm();                       // G1: one dummy chunk at model construction (the rocBLAS shape lookups at load)
    void head_pf(int P, int r, float * all_out);
    NmPf & PF() { return pf_[slot_of(LV().side_, LV().rank_)]; }
    void layer(int il);
    bool run_attn(int il);
    bool run_gdp(int il);
    bool run_ffn(int il);
    bool run_moe(int il);            // true: the fused kernel also wrote the hyper-connection streams (hc_ffn_*)
    bool mffn_ok(int il) const;      // the fused MoE kernel (k_nm_ffn) applies to this layer
    bool run_moe_fused(int il);
    void nm_fts_print();             // G16: print k_nm_ffn's phase ticks of the profiled token
    bool mv(int il, const char * name, const float * x, void * xq, float * out, bool do_reduce = true,
            const char * hc_mix = nullptr, const char * hc_wr = nullptr, int xcap = 0, int ocap = 0);
    // the mixer's output projection (a column cut of the pair) + its sum + the hyper-connection write in one launch
    bool mv_wo_hc(int il, const char * name, const float * x, void * xq, const char * hc_mix, const char * hc_wr, int xcap = 0);
    void read_hc(int il, const char * hc, const char * norm, float * out, void * outq);
    void write_hc(int il, const char * mix, const char * wr, const float * upd, const float * upd2 = nullptr);
    int slot_of(int side, int rank) const { return side * NG_ + rank; }
    int cur_slot() const { return slot_of(LV().side_, LV().rank_); }
    NmSlot & S() { return slots_[cur_slot()]; }
    const NmSlot & S() const { return slots_[cur_slot()]; }
    int side_of_layer(int il) const { int s = 0; while (s < (int) cuts_.size() && il >= cuts_[s]) ++s; return s; }
    int home_side() const { return nside_ - 1; }
    const Weights & Wof(int il) const { return slots_[slot_of(side_of_layer(il), LV().rank_)].w; }
    // il = c_.n_layer: the MTP head's draft layer, its weights in mtp_w_ (one per home-side rank), its own KV rows
    const Weights & Wt(int il) const { return il >= c_.n_layer ? mtp_w_[(size_t) LV().rank_] : Wof(il); }
    const DevMat & M(int il, const char * n) const { return Wt(il).mat("blk." + std::to_string(il) + "." + n); }
    const float * V(int il, const char * n) const { return Wt(il).vec("blk." + std::to_string(il) + "." + n); }
    const float * GV(int il, int k) const { return slots_[cur_slot()].gv[(size_t) il * 6 + k].as<float>(); }
    const DevMat & lm() const { return slots_[cur_slot()].w.mat("output.weight"); }
    const float * Gl(const char * n) const { return slots_[cur_slot()].w.vec(n); }   // a global vector (the head's)
    int conv_dim_r() const { return HR_ * DL_ * (1 + SR_) + SR_ * HR_ * VG_; }      // the conv channels a rank runs

    const GGUFFile & f_;
    NemochonkConfig c_;
    NemochonkOptions o_;
    const TensorInfo * emb_ = nullptr;
    int n_past_ = 0;
    int E_ = 0, Hq_ = 0, HD_ = 0, G_ = 0, VG_ = 0, SR_ = 0, DL_ = 0, FD_ = 0;   // embd, q heads, head dim, groups, v head, steps, state, ff
    int ID_ = 0, IH_ = 0, ITK_ = 0;         // the indexer's head dim, heads and top-k
    bool idx_on_ = false;                   // the indexer's weights are present (G9_NM_IDX=0: off, dense to n_ctx)
    int HQR_ = 0, HR_ = 0;                  // the q heads / ssm groups one rank runs
    int NG_ = 1, nside_ = 0;                // cards a side, sides
    bool paired_ = false;                   // a side is a pair: the row split
    std::vector<int> cuts_;
    std::vector<NmSlot> slots_;
    std::vector<NmLive> live_;              // one a slot
    std::vector<std::unique_ptr<NmComm>> comms_;
    std::vector<unsigned> bar_next_;        // the fused expert kernel's barrier target, one a slot
    std::vector<unsigned> bar_base_, xbase_;   // the pass's bases: the barrier counter a slot, the exchange block a side
    std::vector<std::unique_ptr<NmGraphs>> dg_;   // G14: a card's recorded decode graphs
    std::exception_ptr werr_;               // rank 1's thread failed
    int ffn_g_ = 0;                          // the fused MoE kernel's grid: the least CU count of the slots
    float * lpin_ = nullptr;                // the logits' pinned stage (n_vocab floats)
    float * mtp_hrow_ = nullptr;            // N4b: the chunk's embeddings, host (pinned), primed once a chunk
    size_t mtp_hrow_n_ = 0;
    hipEvent_t mtp_hrow_ev_[2] = {nullptr, nullptr};   // a rank's copy out of mtp_hrow_ is done
    float * lrows_ = nullptr;               // the MTP verify's pinned rows (NM_MTP_K x n_vocab)
    std::vector<NmPf> pf_;                  // the prefill chunk's scratch, a slot
    int pf_pos0_ = 0;                       // the chunk's first position (the attention's rows)
    // the MTP draft head: its weights and scratch on the home side's cards, the draft's position while a step runs
    // (the attention kernels read it off the card's step), and the chunk's h rows for the prompt's draft rows
    std::vector<Weights> mtp_w_;
    std::vector<NmMtp> mtp_b_;
    bool mtp_on_ = false;
    bool pf_defer_ = false;                 // this chunk defers the recurrent state (commit(a) after it)
    // N1 (the decode-path verify): the pass runs nt columns (nm_nt_; 1: decode) through decode's own kernels: a column
    // c is the decode of token c at position base + c, with the buffers' rows c apart. The mixer saves each column's
    // inputs for commit's re-run (nm_defer_), nm_no_head_ skips the head when the columns run one at a time (the
    // fallback), nm_col_ is that column
    bool nm_defer_ = false, nm_no_head_ = false;
    int nm_nt_ = 1;
    int nm_col_ = 0;
    int nm_vbase_ = -1;                     // forward_n's first position (commit(a) restores the state and re-runs from here)
    void gdp_mix_run(int il, const float * xa, float * qkv, int nt = 1, int xas = 0, int qkvs = 0);
    bool pf_step_ = false;                  // G21: the chunk's kernels read the position off g_nm_step (a recorded graph)
    bool pf_graph_side(int P) const;        // this chunk's side body is a recorded graph (G21)
    uint64_t nm_pf_graph_key(int si, int r, int P) const;
    int mtp_dpos_ = -1;
    int mtp_n_ = 0;                         // the draft's KV rows written (the prompt's positions)
    int pf_last_P_ = 0;                     // the last prefill chunk's tokens (its streams are in pf_[..].streams_)
    int pf_ng_ = 0;                         // the chunk GEMMs' column count (G1: the chunk width; 8: the matvec path)
    int mtp_vocab_ = 0;                     // the draft head's scored ids (0: the whole vocabulary)
    bool pf_head_ = true;                   // this chunk's last row: logits into logits_ (head_pf)
    int pf_ng(int P) const { return pf_ng_ > 0 ? pf_ng_ : std::max(P, pf_[slot_of(LV().side_, LV().rank_)].P); }
    int apos() const { return mtp_dpos_ >= 0 ? mtp_dpos_ : n_past_; }
    void mtp_ranks(const std::function<void(int)> & fn);     // one rank on this thread, rank 1 on a worker (as pass)
    void nm_live(int si);                                   // set_live and the card (a thread may have left another one current)
    void mtp_prime(const int32_t * toks, int P, int pos0);   // the chunk's draft KV rows on the home side
    void mtp_read_h(int P);                                 // the last chunk's h rows -> mtp_b_[..].hr_, ht_ = the last
    void mtp_h_save();                      // the trunk's h at the last position -> mtp_b_[..].ht_

};

} // namespace g9

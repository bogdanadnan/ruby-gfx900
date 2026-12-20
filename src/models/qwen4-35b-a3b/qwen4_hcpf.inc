// Token-parallel hyper-connection mixers of a prefill chunk on the row split (included by qwen4_host.inc).
//
// The mixers are mirrored: both cards run every token's, about 2.4 ms of a 1024-token chunk's mixer on an MI25, 320 of them in 4 K tokens. Here
// card 0 mixes tokens [0, n0), card 1 [n0, nt), and each holds the residual R of its own tokens only. The bus carries what it did: the
// all-reduce of a block's output becomes its first half (TsComm::sum with spt set: a card receives the sums of its own tokens), and
// the mixers' outputs cross instead (xch). R is whole again on both cards for the PLE layer and at the end (the MTP head's input).
// The mixer's own buffers are fp16, so the GEMMs read and write them without conversions.

// R[t][s] += bo[t] 2 sigmoid(inj[t][s]) (bo null: none), xn = rms(R[t][s]) w[s] as fp16. Block (s, t), 256 threads of 4 values, E % 1024 == 0
__global__ void __launch_bounds__(256) k_hcp_norm(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, __half * __restrict__ y, int E, float eps) {
    __shared__ float sh[4];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x, n = E / 1024, tid = threadIdx.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    float4 * xr = (float4 *) (R + r);
    const float4 * wr = (const float4 *) (w + (int64_t) s * E), * br = (const float4 *) (bo + (int64_t) t * E);
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s]))) : 0.0f;
    float4 v[4];
    float ss = 0.0f;
    for (int j = 0; j < n; ++j) {
        const int i = j * 256 + tid;
        float4 x = xr[i];
        if (bo) { const float4 b = br[i]; x.x += b.x * wi; x.y += b.y * wi; x.z += b.z * wi; x.w += b.w * wi; xr[i] = x; }
        v[j] = x; ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / E + eps);
    uint2 * o = (uint2 *) (y + r);
    for (int j = 0; j < n; ++j) {
        const int i = j * 256 + tid;
        const float4 g = wr[i];
        o[i] = make_uint2(ts_h2(sc * v[j].x * g.x, sc * v[j].y * g.y), ts_h2(sc * v[j].z * g.z, sc * v[j].w * g.w));
    }
}
// k_hc_lo on fp16 rows
__global__ void k_hcp_lo(const __half * __restrict__ li, int NL, int rank, int hc, __half * __restrict__ lo2, float * __restrict__ inj) {
    const int t = blockIdx.x;
    const float sc = 1.0f / (float) hc;
    li += (int64_t) t * NL;
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
        const float v = __half2float(li[j]) * sc;
        lo2[(int64_t) t * rank + j] = __float2half(v / (1.0f + expf(-v)));
    }
    if (inj) for (int s = threadIdx.x; s < hc; s += blockDim.x) inj[t * hc + s] = __half2float(li[rank + s]) * sc;
}
// k_hc_mix on fp16 norms and gates, 4 values a thread, no q8_1 (its readers quantise the joined rows). Grid (E / 1024, nt)
__global__ void __launch_bounds__(256) k_hcp_mix(const __half * __restrict__ xn, const __half * __restrict__ g, int E, int hc, float * __restrict__ x) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const uint2 * xb = (const uint2 *) (xn + (int64_t) t * hc * E) + i, * gb = (const uint2 *) (g + (int64_t) t * hc * E) + i;
    float a[4] = {};
    for (int s = 0; s < hc; ++s) {
        const uint2 xv = xb[s * (E / 4)], gv = gb[s * (E / 4)];
        a[0] += ts_hf(xv.x) * (1.0f / (1.0f + expf(-ts_hf(gv.x)))); a[1] += ts_hf(xv.x >> 16) * (1.0f / (1.0f + expf(-ts_hf(gv.x >> 16))));
        a[2] += ts_hf(xv.y) * (1.0f / (1.0f + expf(-ts_hf(gv.y)))); a[3] += ts_hf(xv.y >> 16) * (1.0f / (1.0f + expf(-ts_hf(gv.y >> 16))));
    }
    const float sc = 1.0f / (float) hc;
    ((float4 *) (x + (int64_t) t * E))[i] = make_float4(a[0] * sc, a[1] * sc, a[2] * sc, a[3] * sc);
}

// G9_HC_PF (default 1): this path; 0: both cards mix every token
bool Qwen35::hcp_on(int nt) {
    static const bool on = !getenv("G9_HC_PF") || atoi(getenv("G9_HC_PF")) != 0;
    const QwenConfig & c = c_;
    if (!on || !rs_ || !comm_ || !comm_->lbuf[0] || dfl_ || !cuts_.empty() || !gemm_ || nt / 2 <= mv_cols_ || c.n_embd % 1024 || c.n_embd > 4096) return false;
    const DevMat & Wd = M(L(0, "hc_attn_down_inject.weight")), & Wu = M(L(0, "hc_attn_up.weight"));
    return dq_supported(Wd.L.type) && dq_supported(Wu.L.type) && Wd.L.K % 32 == 0 && Wu.L.K % 32 == 0 && !Gemm::int8_path(Wd) && !Gemm::int8_path(Wu);
}

void Qwen35::q4_body_pf(int nt, const int pos4[4], int pbase) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank, r = ts_rank_, n0 = (nt + 1) / 2, a = r ? n0 : 0, nh = r ? nt - n0 : n0, b = r ? 0 : n0, no = nt - nh;
    static const bool x16 = !getenv("G9_HC_X16") || atoi(getenv("G9_HC_X16")) != 0;   // the mixers' outputs cross as fp16 (both cards keep the rounded rows)
    struct Half {   // TsComm::sum of a whole chunk's output: the own tokens' rows only
        TsComm & C; int r;
        Half(TsComm & C_, int r_, size_t own, size_t all) : C(C_), r(r_) { C.spo[r] = own; C.spt[r] = all; }
        ~Half() { C.spt[r] = 0; }
    } half{*comm_, r, (size_t) nh * E, (size_t) nt * E};
    float * R = hres_.as<float>() + (size_t) a * HW, * x = xn_.as<float>(), * bo = t_.as<float>() + (size_t) a * E;
    __half * xh = hxn_.as<__half>(), * li = hli_.as<__half>(), * lo = hlo2_.as<__half>(), * g = hgate_.as<__half>();
    auto mix = [&](const std::string & p, bool inject, const float * add) {
        const DevMat & Wd = M(p + (inject ? "down_inject.weight" : "down.weight")), & Wu = M(p + "up.weight");
        part(POTHER);
        k_hcp_norm<<<dim3(c.hc, nh), 256, 0, st_>>>(R, add, q4_inj(), Vv(p + "norm.weight"), xh, E, c.eps);
        gemm_->run_h(Wd, xh, li, nh);
        k_hcp_lo<<<nh, 256, 0, st_>>>(li, (int) Wd.L.N, RK, c.hc, lo, inject ? q4_inj() : nullptr);
        gemm_->run_h(Wu, lo, g, nh);
        k_hcp_mix<<<dim3(E / 1024, nh), 256, 0, st_>>>(xh, g, E, c.hc, x + (size_t) a * E);
        part(PMIX);
        comm_->xch(r, x + (size_t) a * E, (size_t) nh * E, x + (size_t) b * E, (size_t) no * E, st_, x16, false);
        part(PJOIN);
        q8_src_ = nullptr;
    };
    auto post = [&] { k_hc_post<<<dim3((E + 255) / 256, nh), 256, 0, st_>>>(R, bo, q4_inj(), E, c.hc); };
    auto whole = [&] { comm_->xch(r, R, (size_t) nh * HW, hres_.as<float>() + (size_t) b * HW, (size_t) no * HW, st_, false, false); };
    const float * pend = nullptr;
    part(-nt);
    for (int il = 0; il < c.n_layer; ++il) {
        if (il == c.ple_layer) {
            if (pend) { post(); whole(); }   // before the first block every row is here (q4_embed)
            pend = nullptr;
            ple_apply(nt);
        }
        mix(L(il, "hc_attn_"), true, pend);
        if (c.is_recr[il]) layer_gdn_pf(il, nt);
        else {
            attn_mv9(il, nt, pbase);
            if (idx_on_) qsa_index(il, nt, pbase);
            layer_attn(il, pos4, nt, pbase);
            m9_att_ = 0;
        }
        part(c.is_recr[il] ? PGDN : PATT);
        mix(L(il, "hc_ffn_"), true, bo);
        layer_moe(il, nt);
        part(PFFN);
        pend = bo;
    }
    mix("output_hc_", false, pend);
    if (mtp_on_) { whole(); G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_)); }   // the MTP h
    part(PMIX, true);
}

// Save a canonical PLE convolution half so restoring a device checkpoint
// doesn't also need to save the host ping-pong selector.
void Qwen35::prepare_checkpoint() {
    if (ts_fan()) { ts_run([](Qwen35 & r) { r.prepare_checkpoint(); }); return; }
    if (ts_ && ts_->met) {   // G9_SPLIT_CANCEL's split_edge: rank 1 waits at a chunk's start inside the fanned prefill, its thread idle
        G9_CK(hipSetDevice(sdev_peer_[side_]));
        ts_->peer->prepare_checkpoint();
        G9_CK(hipSetDevice(ts_dev_));
    }
    if (!pconv_.p || pcp_ == 0) return;
    const size_t bytes = pconv_.n / 2;
    const int ps = cuts_.empty() ? home_side() : side_of_layer(c_.ple_layer);
    hipStream_t s = ps != home_side() ? side_st(ps) : st_;   // layer split: pconv_ lives on the PLE layer's card
    G9_CK(hipMemcpyAsync(pconv_.p, pconv_.as<uint8_t>() + bytes, bytes, hipMemcpyDeviceToDevice, s));
    pcp_ = 0;
}

// Recreate PLE's history from the checkpoint prefix. The server uses a
// negative cache ID for each image row, while PLE hashes the model's image ID.
void Qwen35::restore_checkpoint_prefix(const int32_t * tokens, int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.restore_checkpoint_prefix(tokens, n); }); return; }
    if (!pconv_.p) return;
    pcp_ = 0;
    const int history = (int) ptok_.size();
    for (int i = 0; i < history; ++i) {
        const int p = n - history + i;
        ptok_[i] = p < 0 ? -1 : (tokens[p] < 0 ? c_.ple_img : tokens[p]);
    }
}

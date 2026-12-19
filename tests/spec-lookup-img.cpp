// Audit 2 (G9_LOOKUP_IMG): the n-gram and long lookups of spec_ctl.h must never offer an image row (a negative id in the
// slot's tokens) as a draft: forward_n cannot embed it and the request ends in an error. Host only.
// Run twice: as is (expects no negative draft) and with G9_LOOKUP_IMG=0 (expects the n-gram lookup's negative draft, the
// old bug). This fork's long lookup (LookupCtl::find_ix over a LookupIndex) stops at negative ids either way.
#include "spec_ctl.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    using namespace g9;
    const bool fix = lookup_img_stop();
    // a prompt "... 11 12 13 14 15 16 17 <vision_start> [image rows] <vision_end> ..." and a reply that repeats 11 .. 16:
    // the match ends one token before the image's rows, so the drafts run into them
    std::vector<int32_t> h = {5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 900};
    for (int k = 0; k < 6; ++k) h.push_back(-1 - 1000 * (k + 1));   // image rows: hash-derived negative ids
    h.push_back(901);
    for (int t : {50, 51, 52, 53}) h.push_back(t);                  // the assistant header
    for (int t : {11, 12, 13, 14, 15, 16}) h.push_back(t);          // the reply repeats the text before the image
    const int n = (int) h.size();
    auto H = [&](int i) { return h[i]; };
    int fails = 0;
    auto check = [&](const char * what, const int32_t * d, int c, bool want_neg) {
        bool neg = false;
        printf("%-28s %d drafts:", what, c);
        for (int i = 0; i < c; ++i) { printf(" %d", d[i]); neg = neg || d[i] < 0; }
        const bool ok = neg == want_neg;
        printf("  -> %s\n", ok ? "as expected" : "UNEXPECTED");
        if (!ok) ++fails;
    };
    {   // the long lookup (LookupCtl::find_ix, G9_LOOKUP): the slot's index holds h(0 .. n - 2), as g9-server's S.ix
        LookupIndex ix;
        for (int i = 0; i + 1 < n; ++i) ix.push(h[i]);
        int32_t out[8]; int c = 0, at = -1;
        const int len = LookupCtl::find_ix(ix, true, H, n, out, 7, c, at);
        printf("long lookup: match length %d, %d drafts from %d\n", len, c, at);
        check("LookupCtl::find_ix", out, len ? c : 0, false);   // stops at image rows with or without the switch
    }
    {   // the controller's n-gram lookup (SpecCtl::lookup, G9_NGRAM): k 4..3, up to 4 drafts
        setenv("G9_SPEC_ADAPT", "1", 1);
        SpecCtl ctl;
        ctl.init(2, true);
        int32_t out[8];
        const int c = ctl.lookup(H, n, out, 4);
        check("SpecCtl::lookup", out, c, !fix);
        if (!fix && c == 0) { printf("no match: test broken\n"); ++fails; }
    }
    printf("%s (G9_LOOKUP_IMG=%d)\n", fails ? "FAIL" : "PASS", fix ? 1 : 0);
    return fails ? 1 : 0;
}

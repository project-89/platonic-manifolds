// Count by source token. Grouped positions avoid allocating a dense V by V table.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct Counts {
    std::vector<int> row, col;
    std::vector<float> val;
};

extern "C" Counts* count5(int v, const uint16_t* tokens, int n, const int* ends,
                           int docs, int** rows, int** cols, float** vals) {
    std::vector<int> offsets(v+1), positions(n);
    for (int i=0;i<n;i++) ++offsets[tokens[i]+1];
    for (int i=1;i<=v;i++) offsets[i]+=offsets[i-1];
    auto next=offsets;
    std::vector<uint8_t> span(n,5);
    for (int i=0;i<n;i++) positions[next[tokens[i]]++]=i;
    for (int d=0;d<docs;d++)
        for (int i=ends[d]-1;i>=std::max(ends[d]-5,d?ends[d-1]:0);i--)
            span[i]=ends[d]-i-1;
    auto out=new Counts;
    std::vector<std::array<int,5>> hist(v);
    std::vector<int> touched;
    out->row.push_back(0);
    for (int r=0;r<v;r++) {
        touched.clear();
        for (int j=offsets[r];j<offsets[r+1];j++) {
            const int i=positions[j];
            for (int k=0;k<span[i];k++) {
                const int c=tokens[i+k+1];
                auto& h=hist[c];
                if (!(h[0]|h[1]|h[2]|h[3]|h[4])) touched.push_back(c);
                h[k]++;
            }
        }
        std::sort(touched.begin(),touched.end());
        for (int c:touched) {
            float x=0;
            for (int k=0;k<5;k++) x+=hist[c][k]*(1.0f/(k+1));
            out->col.push_back(c);
            out->val.push_back(x);
            hist[c]={};
        }
        out->row.push_back(out->col.size());
    }
    *rows=out->row.data();
    *cols=out->col.data();
    *vals=out->val.data();
    return out;
}

extern "C" void release_counts(Counts* x) {delete x;}

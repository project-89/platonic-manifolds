// Exact E7c row scan. Small query tiles reuse each reference fingerprint.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
constexpr int top=25, tile=24;
struct Profile {
    uint8_t bits[536];
    int a,b,c;
    double x[15];
};
inline int intersection(const uint8_t* a, const uint8_t* b) {
#if defined(__aarch64__)
    uint8x16_t sums = vdupq_n_u8(0);
#pragma clang loop unroll(full)
    for(int j=0;j<256;j+=16)
        sums = vaddq_u8(sums, vcntq_u8(vandq_u8(vld1q_u8(a+j), vld1q_u8(b+j))));
    return vaddlvq_u8(sums);
#else
    int n=0;
    for(int j=0;j<256;++j) n+=__builtin_popcount(a[j]&b[j]);
    return n;
#endif
}
inline int small(const uint8_t* a, const uint8_t* b) {
    int n=0;
    for(int j=512;j<536;++j) n+=__builtin_popcount(a[j]&b[j]);
    return n;
}
inline double tanimoto(int n,int total) { return total ? double(n)/(total-n) : 1.; }
struct Best {
    double values[top] = {};
    int ids[top] = {};
    void add(double v,int j) {
        if(v<=values[top-1]) return;
        int pos=top-1;
        while(pos && v>values[pos-1]) {
            values[pos]=values[pos-1]; ids[pos]=ids[pos-1]; --pos;
        }
        values[pos]=v; ids[pos]=j;
    }
};
}
extern "C" void nearest(int n, int count, int workers, const uint8_t *bits,
                        const double *desc, int *ids, double *values, double *max4) {
    std::vector<Profile> p(count);
    for(int i=0;i<count;++i) {
        auto& a=p[i];
        std::copy_n(bits+i*536,536,a.bits);
        std::copy_n(desc+i*15,15,a.x);
        a.a=intersection(a.bits,a.bits);
        a.b=intersection(a.bits+256,a.bits+256);
        a.c=small(a.bits,a.bits);
    }
    std::atomic<int> begin{0};
    auto scan=[&]() {
        for(;;) {
            const int start=begin.fetch_add(tile);
            if(start>=count) return;
            const int len=std::min(tile,count-start);
            Best rows[tile];
            double mx[tile]={};
            for(int j=0;j<n;++j) {
                const auto& b=p[j];
                for(int i=0;i<len;++i) {
                    if(start+i==j) continue;
                    const auto& a=p[start+i];
                    double t4=tanimoto(intersection(a.bits,b.bits),a.a+b.a);
                    mx[i]=std::max(mx[i],t4);
                    double sim=.45*t4 + .25*tanimoto(intersection(a.bits+256,b.bits+256),a.b+b.b)
                               + .20*tanimoto(small(a.bits,b.bits),a.c+b.c);
                    if(sim+.1<=rows[i].values[top-1]) continue;
                    double d=0;
                    for(int k=0;k<15;++k) {
                        double dx=a.x[k]-b.x[k]; d+=dx*dx;
                    }
                    rows[i].add(sim+.10*std::exp(-d/30),j);
                }
            }
            for(int i=0;i<len;++i) {
                std::copy_n(rows[i].ids,top,ids+(start+i)*top);
                std::copy_n(rows[i].values,top,values+(start+i)*top);
                max4[start+i]=mx[i];
            }
        }
    };
    std::vector<std::thread> ts;
    for(int i=0;i<workers;++i) ts.emplace_back(scan);
    for(auto& t:ts) t.join();
}

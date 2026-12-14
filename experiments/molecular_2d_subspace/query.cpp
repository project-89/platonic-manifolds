// Reuse the locked E7c kernel primitives and tie policy for external rows.
#include "../molecular_2d_matrix/nearest.cpp"

extern "C" void external(int n, int history, int count, const uint8_t *bits,
                         const double *desc, int *ids, double *weights, double *maximum) {
    // [0,n) are graph anchors, [0,history) are excluded from the fresh panels.
    std::vector<std::array<int,3>> pop(history + count);
    for (int i=0; i<history+count; ++i) {
        auto a = bits + i*536;
        pop[i] = {intersection(a,a), intersection(a+256,a+256), small(a,a)};
    }
    std::atomic<int> start{0};
    auto run = [&]() {
        for (;;) {
            int i = start.fetch_add(1);
            if (i>=count) return;
            int q = history+i;
            auto a = bits+q*536;
            Best best;
            double peak=0;
            for (int j=0; j<history; ++j) {
                auto b=bits+j*536;
                double t=tanimoto(intersection(a,b),pop[q][0]+pop[j][0]);
                peak=std::max(peak,t);
                if (j>=n) continue;
                double score=.45*t+.25*tanimoto(intersection(a+256,b+256),pop[q][1]+pop[j][1])
                    +.20*tanimoto(small(a,b),pop[q][2]+pop[j][2]);
                if (score+.1<=best.values[top-1]) continue;
                double dist=0;
                for (int k=0;k<15;++k) {
                    double dx=desc[q*15+k]-desc[j*15+k];
                    dist+=dx*dx;
                }
                best.add(score+.10*std::exp(-dist/30),j);
            }
            maximum[i]=peak;
            std::copy_n(best.ids,top,ids+i*top);
            std::copy_n(best.values,top,weights+i*top);
        }
    };
    std::vector<std::thread> threads;
    for(int i=0;i<6;++i) threads.emplace_back(run);
    for(auto &t:threads) t.join();
}

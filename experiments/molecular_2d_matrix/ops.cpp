// Row-local arithmetic. Row scheduling cannot affect any summation order.
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <cmath>

template<class F> void chunks(int n,int workers,F f){
    std::atomic<int> next{0};
    auto body=[&](){
        for(;;) {
            int a=next.fetch_add(48);
            if(a>=n) return;
            for(int i=a;i<std::min(n,a+48);++i) f(i);
        }
    };
    std::vector<std::thread> ts;
    for(int t=0;t<workers;++t) ts.emplace_back(body);
    for(auto& t:ts) t.join();
}
extern "C" void apply(int n,int d,int workers,const int* p,const int* j,
                       const float* w,const float* z,float* out) {
    chunks(n, workers, [&](int i){
        float* __restrict row=out+i*d;
        std::fill_n(row,d,0.f);
        for(int k=p[i];k<p[i+1];++k) {
            const float* __restrict x=z+j[k]*d;
            for(int a=0;a<d;++a) row[a]+=w[k]*x[a];
        }
    });
}

// Solve unit-sphere local insertion in the covariance eigenbasis.
// The bracket is for the shift above the lowest eigenvalue.
extern "C" void secular(int n,int d,int workers,const double* eig,
                        const float* pulls,float* result,double* error){
    chunks(n,workers,[&](int i){
        const float* b=pulls+i*d;
        double b2=0;
        for(int j=0;j<d;++j) b2+=double(b[j])*b[j];
        double lo=0, hi=std::sqrt(b2);
        for(int step=0;step<43;++step) {
            double mid=(lo+hi)*.5, s=0;
            for(int j=0;j<d;++j) {
                double v=b[j]/(mid+eig[j]);
                s+=v*v;
            }
            if(s>1) lo=mid;
            else hi=mid;
        }
        double norm=0;
        for(int j=0;j<d;++j) {
            float v=b[j]/(hi+eig[j]);
            norm+=double(v)*v;
            result[i*d+j]=v;
        }
        error[i]=std::abs(norm-1.);
    });
}

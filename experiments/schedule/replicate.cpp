#include "backend.cpp"
#include <fstream>
#include <ctime>
#include <cstdio>

std::string fingerprint() {
    std::string hashes;
    for (auto& value : run.state) {
        auto w = mlx::core::contiguous(value);
        mlx::core::eval(w);
        hashes += digest(reinterpret_cast<const uint8_t*>(w.data<float>()), w.size()*4);
    }
    return digest(reinterpret_cast<const uint8_t*>(hashes.data()), hashes.size());
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    long deadline = std::stol(argv[1]);
    std::vector<uint64_t> ops{1,8192};
    for (int i=0;i<8;i++) ops.insert(ops.end(), {2,512,3,2,4,512,2,512,5,1408,4,512});
    ops.insert(ops.end(), {6,512});
    std::ifstream input("train.rows",std::ios::binary);
    std::vector<uint16_t> rows(std::filesystem::file_size("train.rows")/2);
    if (!input.read(reinterpret_cast<char*>(rows.data()),rows.size()*2) || rows.size()<3251*513*16) return 3;
    auto cursor=bg_start(ops.data(),ops.size(),512,4,512,4,
                  reinterpret_cast<uint8_t*>(rows.data()),rows.size()*2,3,15481);
    if (cursor!=0 || run.count!=50 || run.state.size()!=150) return 4;
    std::vector<uint32_t> batch(513*16);
    auto update = [&](int step, double lr) {
        if(std::time(nullptr)>=deadline) std::exit(5);
        std::copy_n(rows.data()+(step-1)*batch.size(),batch.size(),batch.begin());
        double stats[4];
        if(bg_update(batch.data(),batch.size(),step,lr,stats,4)) std::exit(7);
        std::fprintf(stderr,"%d %.14g %.9f %.1f\n",step,lr,stats[0],stats[2]);
    };
    for(int s=1;s<=2601;s++) update(s,0.0003*std::min(1.0,s/(15481*0.02)));
    const auto prefix=run.state;
    const auto hash=fingerprint();
    for(int arm=0;arm<2;arm++){
        run.state=prefix;
        run.step=2601;
        if(fingerprint()!=hash) return 9;
        std::fprintf(stderr,"branch %s %s\n",arm?"two_drop":"cooldown",hash.c_str());
        for(int j=1;j<=650;j++){
            double lr=arm ? (j<=149 ? 0.0003 : j<=500 ? 0.000165 : 0.00003)
                          : 0.00003+0.00027*(650-j)/650.;
            update(2601+j,lr);
        }
        for(int i=0;i<run.count;i++){
            auto w=mlx::core::contiguous(run.state[i]);
            mlx::core::eval(w);
            if(std::fwrite(w.data<float>(),sizeof(float),w.size(),stdout)!=w.size()) return 8;
        }
        std::fflush(stdout);
    }
}

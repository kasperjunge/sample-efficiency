// Build against the original MLX trainer. Keep snapshots in memory via a pipe.
#include "backend.cpp"
#include <fstream>
#include <ctime>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    std::string policy(argv[1]);
    long deadline = std::stol(argv[2]);
    std::vector<uint64_t> ops{1,8192};
    for (int i=0;i<8;i++) ops.insert(ops.end(), {2,512,3,2,4,512,2,512,5,1408,4,512});
    ops.insert(ops.end(), {6,512});
    std::ifstream input("train.rows",std::ios::binary);
    std::vector<uint16_t> rows(std::filesystem::file_size("train.rows")/2);
    if (!input.read(reinterpret_cast<char*>(rows.data()),rows.size()*2)) return 3;
    auto cursor=bg_start(ops.data(),ops.size(),512,4,512,4,
                  reinterpret_cast<uint8_t*>(rows.data()),rows.size()*2,3,15481);
    if (cursor!=2601) return 4;
    if(policy!="fresh" && policy!="replay") return 6;
    std::ifstream selection(policy+".idx",std::ios::binary);
    std::vector<uint16_t> tail(10400*513);
    for(size_t i=0;i<10400;i++){
        uint32_t index;
        if(!selection.read(reinterpret_cast<char*>(&index),4) || index>=rows.size()/513) return 9;
        if((index<41616)!=(policy=="replay")) return 10;
        std::copy_n(rows.data()+index*513,513,tail.data()+i*513);
    }
    std::cerr<<"tail "<<digest(reinterpret_cast<uint8_t*>(tail.data()),tail.size()*2)<<"\n";
    std::vector<uint32_t> batch(513*16);
    for(int j=1;j<=650;j++){
        if(std::time(nullptr)>=deadline) return 5;
        int step=2601+j;
        double lr=0.00003+0.00027*(650-j)/650.;
        std::copy_n(tail.data()+(j-1)*batch.size(),batch.size(),batch.begin());
        double stats[4];
        if(bg_update(batch.data(),batch.size(),step,lr,stats,4)) return 7;
        std::fprintf(stderr,"%d %.14g %.9f %.1f\n",step,lr,stats[0],stats[2]);
        if(j==650){
            for(int i=0;i<run.count;i++){
                auto w=mlx::core::contiguous(run.state[i]);
                mlx::core::eval(w);
                if(std::fwrite(w.data<float>(),sizeof(float),w.size(),stdout)!=w.size()) return 8;
            }
            std::fflush(stdout);
        }
    }
}

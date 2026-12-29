#include <mlx/mlx.h>
#include <fstream>
#include <ctime>
#include <cstdio>
#include <cmath>

// Column six is the label likelihood, kept separate from the gate inputs.
std::vector<float> features(const uint32_t* ids,int rows,int length){
    std::vector<float> out(rows*length*7);
    int votes[8192]={}, pos[512];
    for(int r=0;r<rows;r++){
        auto x=ids+r*(length+1);
        int start=0;
        for(int t=0;t<length;t++){
            if(x[t]>=8189){start=t+1;continue;}
            int best=0,n=0;
            for(int j=t;j>start;j--){
                if(x[j-1]!=x[t]) continue;
                int k=1;
                while(k<4 && j-k>start && x[j-1-k]==x[t-k]) ++k;
                if(k>best){best=k;n=0;}
                if(k==best) pos[n++]=j;
            }
            if(!n) continue;
            int mode=0;
            for(int i=0;i<n;i++) mode=std::max(mode,++votes[x[pos[i]]]);
            float* f=out.data()+7*(r*length+t);
            f[0]=1; f[1]=best/4.f; f[2]=std::log1p(float(n))/6;
            f[3]=std::log1p(float(t+1-pos[0]))/6; f[4]=float(mode)/n;
            f[5]=1; f[6]=float(votes[x[t+1]])/n;
            for(int i=0;i<n;i++) votes[x[pos[i]]]=0;
        }
    }
    return out;
}
#include "backend.cpp"

void save_gate(int step){
    std::unordered_map<std::string,array> values;
    for(int i=0;i<51;i++) values.emplace(std::to_string(i),i==50?run.state[i]:astype(run.state[i],bfloat16));
    save_safetensors("gate-"+std::to_string(step)+".safetensors",values,{{"step",std::to_string(step)}});
}

int main(int argc,char** argv){
    if(argc!=2) return 2;
    if(std::string(argv[1])=="features"){
        std::vector<uint16_t> row(513);
        while(std::cin.read(reinterpret_cast<char*>(row.data()),1026)){
            std::vector<uint32_t> x(row.begin(),row.end());
            auto f=features(x.data(),1,512);
            if(std::fwrite(f.data(),4,f.size(),stdout)!=f.size()) return 8;
        }
        return 0;
    }
    long deadline = std::stol(argv[1]);
    std::vector<uint64_t> ops{1,8192};
    for (int i=0;i<8;i++) ops.insert(ops.end(), {2,512,3,2,4,512,2,512,5,1408,4,512});
    ops.insert(ops.end(), {6,512});
    std::ifstream input("train.rows",std::ios::binary);
    std::vector<uint16_t> rows(std::filesystem::file_size("train.rows")/2);
    if (!input.read(reinterpret_cast<char*>(rows.data()),rows.size()*2) || rows.size()<3251*513*16) return 3;
    auto cursor=bg_start(ops.data(),ops.size(),512,4,512,4,
                  reinterpret_cast<uint8_t*>(rows.data()),rows.size()*2,3,15481);
    if (cursor!=0 || run.count!=51 || run.state.size()!=153) return 4;
    std::vector<uint32_t> batch(513*16);
    auto update = [&](int step, double lr) {
        if(std::time(nullptr)>=deadline) std::exit(5);
        std::copy_n(rows.data()+(step-1)*batch.size(),batch.size(),batch.begin());
        double stats[4];
        if(bg_update(batch.data(),batch.size(),step,lr,stats,4)) std::exit(7);
        std::fprintf(stderr,"%d %.14g %.9f %.1f\n",step,lr,stats[0],stats[2]);
    };
    for(int s=1;s<=2601;s++) update(s,0.0003*std::min(1.0,s/(15481*0.02)));
#ifndef ENDPOINT_ONLY
    save_gate(2601);
#endif
    for(int j=1;j<=650;j++) update(2601+j,0.00003+0.00027*(650-j)/650.);
    save_gate(3251);
}

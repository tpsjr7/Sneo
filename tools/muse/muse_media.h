#pragma once
#include <list>
#include <unordered_map>
#include <string>
#include <vector>
#include <cstring>
#include <iostream>

extern "C" const char* museStage(const char*);
extern "C" const char* museEncode(const char*, size_t, void*, void(*)(void*,const float*,int));
extern "C" void museRelease();

// Generation is serialized by thinking. Entries are scoped to this one model/pack.
// Full byte equality prevents digest collisions. Never recycle a KV identity.
struct MusePicture {
    int key;
    std::string file;
    std::vector<float> rows;
    size_t bytes() const { return file.capacity()+4*rows.capacity(); }
    int count() const { return int(rows.size()/6656); }
};
inline std::list<MusePicture> museCacheRows;
inline thread_local std::unordered_map<int,const MusePicture*> museActive;
inline const float* museImageRow(int id){
    const unsigned offset = ~unsigned(id);
    auto it=museActive.find(int(offset/4096));
    if(it==museActive.end() || int(offset%4096)>=it->second->count()) return nullptr;
    return it->second->rows.data()+6656*(offset%4096);
}
inline thread_local SOCKET museClient=INVALID_SOCKET;
inline bool museCancelled(){
    if(museClient==INVALID_SOCKET) return false;
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(museClient,&readable);
    timeval timeout{};
    char c;
    return select(0,&readable,nullptr,nullptr,&timeout)>0 && recv(museClient,&c,1,MSG_PEEK)<=0;
}
struct MuseImages {
    ~MuseImages(){ museActive.clear(); museClient=INVALID_SOCKET; }
    bool expand(const std::vector<std::string>& files, std::vector<int>& ids, int limit, std::string& error){
        struct Release { ~Release(){ museRelease(); } } release;
        static int next=1;
        constexpr size_t budget=3ull<<30;
        size_t used=0,added=0,hits=0;
        bool firstMiss=true;
        for(auto& p:museCacheRows) used+=p.bytes();
        std::vector<int> expanded;
        for(int id:ids){
            if(id!=200092){ expanded.push_back(id); continue; }
            if(museCancelled()){error="Image request cancelled";return false;}
            if(added>=files.size()){error="Unbound image marker";return false;}
            const auto& bytes=files[added++];
            auto it=museCacheRows.begin();
            while(it!=museCacheRows.end() && it->file!=bytes) ++it;
            if(it!=museCacheRows.end()){
                ++hits;
                museCacheRows.splice(museCacheRows.begin(),museCacheRows,it);
            } else {
                if(next>=524288){error="Image identity limit reached";return false;}
                // Windows may report more logical CUDA memory than physical free VRAM.
                if(firstMiss){
                    auto& nv=nvmlLink();
                    unsigned long long mem[3]={};
                    if(nv.ready && nv.device && nv.getMemory && nv.getMemory(nv.device,mem)==0 &&
                       mem[1]<(1024ull<<20)){
                        error="Insufficient free VRAM for image encoding";return false;
                    }
                    firstMiss=false;
                }
                MusePicture pic{next++,bytes,{}};
                auto save=[](void* dest,const float* values,int n){
                    static_cast<MusePicture*>(dest)->rows.assign(values,values+6656*n);
                };
                if(auto e=museEncode(bytes.data(),bytes.size(),&pic,save)){error=e;return false;}
                while(used+pic.bytes()>budget){
                    auto victim=museCacheRows.end();
                    do {
                        if(victim==museCacheRows.begin()){error="Active images exceed 3 GiB";return false;}
                        --victim;
                    } while(museActive.count(victim->key));
                    used-=victim->bytes();
                    museCacheRows.erase(victim);
                }
                used+=pic.bytes();
                museCacheRows.push_front(std::move(pic));
            }
            auto& p=museCacheRows.front();
            museActive[p.key]=&p;
            if(expanded.size()+p.count()>size_t(limit)){error="Images exceed context";return false;}
            for(int i=0;i<p.count();++i) expanded.push_back(-1-p.key*4096-i);
        }
        if(added!=files.size()){error="Unmatched image data";return false;}
        ids.swap(expanded);
        std::cout<<"Muse images="<<added<<" cache_hits="<<hits<<" prompt="<<ids.size()<<std::endl;
        return true;
    }
};

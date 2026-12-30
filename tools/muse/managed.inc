// Restricted Sneo listener for a single basaltd worker. No desktop or cluster API.
static std::string managedKey;
static void managedRequest(SOCKET client) {
    HttpRequest req;
    if (!readHttp(client, req, 32ULL<<20)) return;
    auto end = req.raw.find("\r\n\r\n");
    std::istringstream headers(req.raw.substr(0,end));
    std::string line;
    bool authorized=false;
    while (std::getline(headers,line)) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        auto split=line.find(':');
        if(split==std::string::npos) continue;
        auto name=line.substr(0,split);
        std::transform(name.begin(),name.end(),name.begin(),::tolower);
        if(name=="authorization") {
            auto value=line.substr(split+1);
            value.erase(0,value.find_first_not_of(" \t"));
            authorized=value=="Bearer "+managedKey;
        }
    }
    if (!authorized || !req.origin.empty()) {
        replyHttp(client,403,R"({"error":{"message":"Access denied"}})");
        return;
    }
    if(req.method=="GET" && req.path=="/v1/models") {
        replyHttp(client,200,std::string(R"({"object":"list","data":[{"object":"model","id":"Muse-Glimmer-1.5-30B-INT4-Q4_K","owned_by":"sneo","status":{"value":"loaded"},"draft":"DFlash2","architecture":{"input_modalities":["text")")+(engine.vision?",\"image\"":"")+R"(]},"reasoning":{"supported_efforts":["none","low","medium","high","xhigh"]},"context_length":)"+std::to_string(brain.gpu->contextLimit)+"}]}");
        return;
    }
    if(req.method!="POST" || req.path!="/v1/chat/completions"){
        replyHttp(client,404,R"({"error":{"message":"Unknown endpoint"}})");
        return;
    }
    auto body=parseJson(req.body);
    if(body["messages"].kind!=JSON_LIST){
        replyHttp(client,400,R"({"error":{"message":"messages required"}})");
        return;
    }
    for(auto& m:body["messages"].items) for(auto& p:m["content"].items){
        auto type=p["type"].str();
        if(type=="text" && !p.has("image") && !p.has("image_url") && !p.has("video")) continue;
        auto& link=p["image_url"];
        auto url=link.kind==JSON_TEXT ? link.str() : link["url"].str();
        bool png=url.rfind("data:image/png;base64,iVBORw0KGgo",0)==0;
        bool jpg=url.rfind("data:image/jpeg;base64,/9j/",0)==0;
        if(!engine.vision || type!="image_url" || m["role"].str()=="system" ||
           p.has("video") || p.has("image") || !(png||jpg) || url.size()>22*1024*1024){
            replyHttp(client,400,engine.vision?R"({"error":{"message":"Expected inline PNG or JPEG"}})":R"({"error":{"message":"Sneo Muse is text only"}})");
            return;
        }
    }
    std::cout<<"chat effort="<<body["reasoning_effort"].str("medium")<<" tools="<<body["tools"].items.size()<<std::endl;
    generateLocal(client,body);
}
int main(int argc,char** argv) {
    if((argc!=9 && (argc!=11 || std::string(argv[9])!="--vision-pack")) || std::string(argv[1])!="--port" || std::string(argv[3])!="--api-key-file" ||
        std::string(argv[5])!="--model" || std::string(argv[7])!="--context") return 2;
    auto visible=std::getenv("CUDA_VISIBLE_DEVICES");
    if(!visible || !*visible || std::string(visible).find(',') != std::string::npos) return 3;
    std::ifstream key(argv[4]);
    if(!(key>>managedKey) || managedKey.size()<16) return 4;
    int port=std::stoi(argv[2]);
    std::string path=argv[6];
    engine.context=std::stoi(argv[8]);
    engine.modelFolder=fs::path(path).parent_path().string();
    engine.folderArg=engine.modelFolder;
    engine.backend="gpu";
    engine.contextBits=8;
    engine.mainGpu=0;
    engine.secondGpu=false;
    engine.speculate=true;
    engine.vision=argc==11;
    engine.apiPort=port;
    if(!startSockets()) return 5;
    engine.gpus=listGpus();
    if(engine.gpus.size()!=1 || !engine.gpus.front().nvml) return 6;
    nvmlLink().device=engine.gpus.front().nvml;
    engine.selfStats=readNode(engine.modelFolder);
    engine.selfName=engine.selfStats.host.nodeName;
    if(!loadModel(path)) return 7;
    loadBrain(path,nextLoad());
    if(brainState!=2 || !brain.gpu || !brain.gpu->museFlash || !brain.gpu->muse || brain.gpu->contextLimit!=engine.context){
        std::cerr<<"Sneo Muse DFlash or requested context unavailable: "<<brainProblem<<" capacity="<<(brain.gpu?brain.gpu->contextLimit:0)<<std::endl;
        return 8;
    }
    if(engine.vision){
        if(!useCuda() || !words || brain.gpu->file.hidden!=6656 || brain.gpu->museEps!=1e-5f ||
           words->find("<|image_start|>")!=200080 || words->find("<|patch|>")!=200092 ||
           words->find("<|image_end|>")!=200081) return 10;
        if(auto e=museStage(argv[10])){std::cerr<<e<<std::endl;return 11;}
    }
    SOCKET http=listenTcp(port,"127.0.0.1");
    if(http==INVALID_SOCKET) return 9;
    std::cout<<"Sneo Muse DFlash2 "<<(engine.vision?"vision":"text-only")<<" ready, context="<<engine.context<<std::endl;
    for(;;){
        SOCKET client=accept(http,nullptr,nullptr);
        if(client==INVALID_SOCKET) continue;
        std::thread([client]{
            try{managedRequest(client);}catch(...){replyHttp(client,500,R"({"error":{"message":"Sneo request failed"}})");}
            closesocket(client);
        }).detach();
    }
}

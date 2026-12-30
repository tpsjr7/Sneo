#include "net.h"
#include "gguf.h"
#include "chat.h"
#include "serve.h"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    ModelFile model;
    Tokenizer tok;
    std::string err;
    if (argc!=2 || !openModel(argv[1],model,err) || !tok.load(model,err)) {
        std::cerr<<err;
        return 2;
    }
    assert(tok.find("self")>=0);
    assert(tok.find("<|patch|>")==200092);
    auto input=parseJson(R"([{"role":"user","content":[{"type":"text","text":"<|patch|>"},{"type":"image_url"},{"type":"image_url"}]}])");
    for (auto effort:{"none","low","medium","high","xhigh"}) {
        auto options=chatOptions(parseJson(std::string("{\"reasoning_effort\":\"")+effort+"\"}"));
        options.muse=true;
        std::string prompt;
        assert(renderChat(input,parseJson("[]"),options,prompt,err));
        auto ids=tok.encode(prompt,true);
        for (int token:{200080,200092,200081}) assert(std::count(ids.begin(),ids.end(),token)==2);
        std::string level=effort;
        if (level=="none") {
            assert(prompt.find("Reasoning strength:")==std::string::npos);
            assert(prompt.find("assistant to=user<|message|>")!=std::string::npos);
        } else {
            std::string strength=level=="low"?"8":level=="medium"?"32":level=="high"?"256":"512";
            assert(prompt.find("Reasoning strength: "+strength+".")!=std::string::npos);
            assert(prompt.find("assistant to=user")==std::string::npos);
        }
    }
    Sampling defaults;
    defaults.topK=metaWhole(model,"general.sampling.top_k",64);
    std::vector<float> scores(tok.tokens.size());
    for(size_t j=0;j<scores.size();++j) scores[j]=-.0001f*j;
    auto req=readGenerateRequest(parseJson("{}"),defaults);
    assert(req.topK==64 && buildChoices(scores,req,{}).size()==61);
    req.topP=1;
    req.topK=0;
    assert(buildChoices(scores,req,{}).size()==scores.size());
    req.temperature=0;
    assert(buildChoices(scores,req,{}).size()==1);
    std::cout<<"Passed Muse token binding, reasoning modes and sampling checks\n";
}

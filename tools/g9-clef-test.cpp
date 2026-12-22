#include "clef-api.h"
#include <iostream>
using namespace g9::clef;
int main() {
    auto tok=[](const std::string & s){ return std::vector<int32_t>(s.begin(),s.end()); };
    auto req=Json::parse(R"({"model":"clef-2","state":{"z":3,"a":1},"questions":{"z":{"type":"noul"},"a":{"type":"choice","criteria":{"z":"last","b":"first"}},"s":{"type":"score","criteria":["bad","ok","good"]}}})");
    auto r=encode(req,4096,tok);
    auto text=std::string(r.ids.begin(),r.ids.end());
    require(text.find("{\"a\":1,\"z\":3}")!=std::string::npos, "state key order");
    require(r.fields.at(0).id=="z" && r.fields.at(1).keys[0]=="b", "field/option order");
    auto sp=r.fields[1].spans[0];
    require(text.substr(sp.begin,sp.end-sp.begin)==R"({"description":"first","option_id":"b"})","span");
    auto answer=response(req,r,{0,0,1,2,0,0,0}).at("answers");
    require(answer["z"]["noul"]==0.5 && answer["a"]["choice"]=="z" && answer["s"]["score"]==1,"answers");
    req["max_length"]=r.ids.size()-4;
    auto short_r=encode(req,4096,tok);
    require(short_r.kept==r.state-4 && short_r.fields[1].spans[0].begin==sp.begin-4,"truncation");
    for (auto invalid: {Json(0),Json(2),Json(-1),Json(65536),Json("16")}) {
        req["max_length"]=invalid;
        try { encode(req,4096,tok); return 1; } catch (const std::invalid_argument &) {}
    }
    const auto normal = parse_request(R"({"state":{"array":[{"label":"[[[ ]]]"}]}})");
    require(normal["state"]["array"][0]["label"] == "[[[ ]]]", "quoted brackets and regular nested records");
    for (const char * field : {"state", "instructions", "criteria"}) {
        const auto body = std::string("{\"") + field + "\":" + std::string(130, '[') + "0" +
                          std::string(130, ']') + "}";
        bool rejected = false;
        try { (void) parse_request(body); } catch (const std::invalid_argument &) { rejected = true; }
        if (!rejected) { std::cerr << "FAIL Clef parser accepted over-depth " << field << '\n'; return 1; }
    }
    std::cout << "PASS Clef parser depth limit\n";
    std::cout<<"PASS Clef-2 SystemOne schema, spans, truncation and probabilities\n";
}

// SPDX-License-Identifier: AGPL-3.0-only
// The same odds from llama.cpp (libllama): GGUF FILE
#include "llama.h"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static std::vector<llama_token> ids(const std::string&s){std::vector<llama_token> v;std::stringstream q(s);std::string t;while(std::getline(q,t,','))v.push_back(std::stoi(t));return v;}
int main(int c,char**a){
  llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
  llama_backend_init();
  auto m=llama_model_load_from_file(a[1],llama_model_default_params());
  auto p=llama_context_default_params();p.n_ctx=2048;p.n_batch=2048;p.n_ubatch=512;p.n_threads=p.n_threads_batch=4;
  auto x=llama_init_from_model(m,p);int V=llama_vocab_n_tokens(llama_model_get_vocab(m));
  std::ifstream f(a[2]);std::string l;int i=0;
  while(std::getline(f,l)){auto s=l.find(' ');auto t=ids(l.substr(0,s)),g=ids(l.substr(s+1));size_t n0=t.size();t.insert(t.end(),g.begin(),g.end()-1);
    llama_memory_clear(llama_get_memory(x),true);
    auto b=llama_batch_init(t.size(),0,1);b.n_tokens=t.size();
    for(size_t k=0;k<t.size();k++){b.token[k]=t[k];b.pos[k]=k;b.n_seq_id[k]=1;b.seq_id[k][0]=0;b.logits[k]=k+1>=n0;}
    if(llama_decode(x,b))return 1;
    double nll=0;int ok=1;
    for(size_t j=0;j<g.size();j++){float*r=llama_get_logits_ith(x,n0-1+j);float mx=-1e30;for(int v=0;v<V;v++)mx=std::max(mx,r[v]);double z=0;for(int v=0;v<V;v++)z+=std::exp((double)r[v]-mx);nll+=std::log(z)-(r[g[j]]-mx);ok&=r[g[j]]==mx;}
    llama_batch_free(b);printf("%d %.4f %d\n",i++,nll,ok);fflush(stdout);}
}

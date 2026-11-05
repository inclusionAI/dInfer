// Standalone diagnostic: exact labelled directed-graph isomorphism rooted at
// the canvas start, with immutable token-group membership fingerprints.
// Rejects any terminal/edge/group difference and checks EVERY reachable cell.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint32_t;constexpr U NONE=UINT32_MAX;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Edge{U group,target;};
struct Graph{
 U horizon,n,m;std::vector<U> offsets;std::vector<Edge> edges;std::vector<uint8_t> terminal;std::vector<std::string> groups;
 explicit Graph(const char* path){std::ifstream f(path,std::ios::binary);check(bool(f),"open graph");
  auto read=[&](void* data,size_t n){f.read(static_cast<char*>(data),n);check(bool(f),"truncated graph");};
  char magic[8];read(magic,8);check(!std::memcmp(magic,"NSISO001",8),"magic");U h[6];read(h,sizeof(h));
  horizon=h[0];n=h[1];m=h[2];U terms=h[3],ngroups=h[4],nranges=h[5];check(n&&n<8000000&&m<80000000,"graph cap");
  std::vector<U> ranges(size_t(nranges)*5);read(ranges.data(),ranges.size()*4);offsets.resize(size_t(n)+1);
  uint64_t count=0;
  for(size_t j=0;j<ranges.size();j+=5){U first=ranges[j],len=ranges[j+1],source=ranges[j+2],target=ranges[j+3],group=ranges[j+4];
   check(first==count&&uint64_t(source)+len<=n&&uint64_t(target)+len<=n&&group<ngroups,"range bounds");count+=len;
   for(U i=0;i<len;++i)++offsets[source+i+1];}
  check(count==m,"edge count");for(U i=0;i<n;++i)offsets[i+1]+=offsets[i];edges.resize(m);auto cursors=offsets;
  for(size_t j=0;j<ranges.size();j+=5)for(U i=0;i<ranges[j+1];++i)
   edges[cursors[ranges[j+2]+i]++]={ranges[j+4],ranges[j+3]+i};
  terminal.resize(n);for(U i=0;i<terms;++i){U cell;read(&cell,4);check(cell<n&&!terminal[cell],"terminal bounds/duplicate");terminal[cell]=1;}
  for(U i=0;i<ngroups;++i){std::string key(32,'\0');read(key.data(),32);groups.push_back(std::move(key));}
  check(f.peek()==std::char_traits<char>::eof(),"trailing bytes");
 }
 void normalize(const std::map<std::string,U>& ids){
  std::vector<U> mapping;for(const auto& key:groups)mapping.push_back(ids.at(key));
  for(auto& edge:edges)edge.group=mapping[edge.group];
  for(U i=0;i<n;++i){auto begin=edges.begin()+offsets[i],end=edges.begin()+offsets[i+1];
   std::sort(begin,end,[](auto a,auto b){return a.group<b.group;});
   for(auto at=begin;at!=end;++at)if(at!=begin)check(at->group!=(at-1)->group,"duplicate group in row");}
 }
};
int main(int argc,char** argv){try{
 check(argc==3,"usage: compare_graphs left.bin right.bin");Graph a(argv[1]),b(argv[2]);
 check(a.n==b.n&&a.m==b.m&&a.horizon==b.horizon,"shape mismatch");
 std::map<std::string,U> ids;for(const auto& key:a.groups)ids.emplace(key,ids.size());
 for(const auto& key:b.groups)check(ids.count(key),"token membership mismatch");
 a.normalize(ids);b.normalize(ids);
 std::vector<U> forward(a.n,NONE),reverse(b.n,NONE),queue{0};forward[0]=reverse[0]=0;
 for(size_t at=0;at<queue.size();++at){U x=queue[at],y=forward[x];check(a.terminal[x]==b.terminal[y],"terminal mismatch");
  U ac=a.offsets[x+1]-a.offsets[x],bc=b.offsets[y+1]-b.offsets[y];check(ac==bc,"outdegree mismatch");
  for(U i=0;i<ac;++i){auto l=a.edges[a.offsets[x]+i],r=b.edges[b.offsets[y]+i];check(l.group==r.group,"edge label mismatch");
   if(forward[l.target]==NONE){check(reverse[r.target]==NONE,"nonbijective graph");forward[l.target]=r.target;reverse[r.target]=l.target;queue.push_back(l.target);}
   else check(forward[l.target]==r.target&&reverse[r.target]==l.target,"edge target mismatch");}
 }
 check(queue.size()==a.n,"unvisited cells");size_t moved=0;for(U i=0;i<a.n;++i)moved+=forward[i]!=i;
 std::cout<<"{\"passed\":true,\"cells\":"<<a.n<<",\"applications\":"<<a.m<<",\"renumbered_cells\":"<<moved<<"}\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

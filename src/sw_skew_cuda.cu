#include "alignment.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        std::cerr << "CUDA error in " << where << ": " << cudaGetErrorString(status) << '\n';
        std::exit(2);
    }
}
#define CUDA_CHECK(call) check((call), #call)
template<class T> struct DeviceBuffer {
    T* ptr=nullptr;
    explicit DeviceBuffer(std::size_t count) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), count*sizeof(T))); }
    ~DeviceBuffer() { if(ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
};
struct Partial { int best; unsigned checksum; unsigned long long position; };
__device__ __forceinline__ Partial identity() { return Partial{0,0,ULLONG_MAX}; }
__device__ __forceinline__ Partial combine(Partial a, Partial b) {
    a.checksum += b.checksum;
    if (b.best>a.best || (b.best==a.best && b.position<a.position)) {
        a.best=b.best; a.position=b.position;
    }
    return a;
}
__device__ __forceinline__ void include(Partial& p, int score, unsigned long long position) {
    p.checksum += static_cast<unsigned>(score);
    if(score>p.best || (score==p.best && position<p.position)) {p.best=score;p.position=position;}
}
// Baseline block reduction: shared memory and a barrier for each tree level.
__device__ Partial shared_reduce(Partial p, Partial* scratch) {
    const unsigned t=threadIdx.x;
    scratch[t]=p; __syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(t<stride) scratch[t]=combine(scratch[t],scratch[t+stride]);
        __syncthreads();
    }
    return scratch[0];
}
__device__ __forceinline__ Partial warp_reduce(Partial p) {
    for(int delta=16;delta;delta/=2) {
        Partial q;
        q.best=__shfl_down_sync(0xffffffffu,p.best,delta);
        q.checksum=__shfl_down_sync(0xffffffffu,p.checksum,delta);
        q.position=__shfl_down_sync(0xffffffffu,p.position,delta);
        p=combine(p,q);
    }
    return p;
}
__device__ Partial shuffle_reduce(Partial p, Partial* warp_scratch) {
    const unsigned lane=threadIdx.x&31, warp=threadIdx.x/32;
    p=warp_reduce(p);
    if(lane==0) warp_scratch[warp]=p;
    __syncthreads();
    p=(threadIdx.x<(blockDim.x+31)/32)?warp_scratch[lane]:identity();
    if(warp==0) p=warp_reduce(p);
    return p; // Only thread 0 consumes this result.
}
__global__ void initialize(Partial* partials,std::size_t count) {
    const std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) partials[i]=identity();
}
__global__ void skew_diagonal_kernel(const char* a,const char* b,std::size_t n,std::size_t m,
                                     std::size_t d,std::size_t first,std::size_t length,int* current,
                                     const int* one,const int* two,const int* three,Scoring scoring,Partial* partials){
    const std::size_t k=blockIdx.x*blockDim.x+threadIdx.x;
    Partial local=identity();
    if(k<length){
        const std::size_t i=first+k,j=d-2*i;
        const int diagonal=(i==1||j==1)?0:three[i-1];
        const int above=i==1?0:two[i-1],before=j==1?0:one[i];
        const int upper_right=(i==1||j==m)?0:one[i-1];
        const int sub=a[i-1]==b[j-1]?scoring.match:scoring.mismatch;
        const int value=max(0,max(diagonal+sub,max(above+scoring.gap,max(before+scoring.gap,upper_right+scoring.gap))));
        current[i]=value;
        include(local,value,static_cast<unsigned long long>(i-1)*m+j-1);
    }
    __shared__ Partial scratch[256];
    const Partial result=shared_reduce(local,scratch);
    if(threadIdx.x==0)partials[blockIdx.x]=combine(partials[blockIdx.x],result);
}

// u=i, v=i+j. Original cells form a parallelogram inside this mapped grid.
// All mapped dependencies point up, left, up-left or up-two-left.
template<bool Registers>
__global__ void skew_tile_kernel(const char* a,const char* b,std::size_t n,std::size_t m,
                                 std::size_t tile,std::size_t d_tile,std::size_t first_tile_row,
                                 int* top,int* left1,int* left2,Scoring scoring,Partial* partials){
    extern __shared__ int memory[];
    int* rolling=memory;
    int* upper=memory+(Registers?0:4*(tile+1));
    int* border1=upper+tile+2;
    int* border2=border1+tile+1;
    int* cached_b=border2+tile+1;
    __shared__ int warp_history[3][2][8];
    __shared__ Partial reduce_scratch[256],warp_scratch[8];
    const unsigned lane=threadIdx.x&31,warp=threadIdx.x/32;
    const std::size_t tr=first_tile_row+blockIdx.x,tc=d_tile-tr;
    const std::size_t i0=tr*tile+1,v0=tc*tile+1,vmax=n+m;
    const std::size_t height=min(tile,n-i0+1),width=min(tile,vmax-v0+1);
    const std::size_t edge=tr*(tile+1),r=threadIdx.x+1;
    if(threadIdx.x==0){
        upper[0]=left2[edge];upper[1]=left1[edge];
        border1[0]=left1[edge];border2[0]=left2[edge];
    }
    if(r<=width)upper[r+1]=top[v0+r-1];
    if(r<=height){border1[r]=left1[edge+r];border2[r]=left2[edge+r];}
    if constexpr(Registers){
        const long long first_j=static_cast<long long>(v0)-static_cast<long long>(i0+height-1);
        for(std::size_t k=threadIdx.x;k<height+width-1;k+=blockDim.x){
            const long long j=first_j+static_cast<long long>(k);
            cached_b[k]=(j>=1&&j<=static_cast<long long>(m))?static_cast<int>(b[j-1]):0;
        }
    }
    const char row_char=r<=height?a[i0+r-2]:'\0';
    __syncthreads(); // Snapshot both left halos and the top border before writes.
    const bool empty=v0+width-1<=i0||v0>i0+height-1+m;
    if(empty){
        if(r<=height){left1[edge+r]=0;left2[edge+r]=width==1?border1[r]:0;}
        if(r<=width)top[v0+r-1]=0;
        if(threadIdx.x==0){left1[edge]=upper[width+1];left2[edge]=upper[width];}
        return; // Uniform block-wide branch; no valid original cells in this tile.
    }
    if(width==1&&r<=height)left2[edge+r]=border1[r];
    int one=0,two=0,three=0;
    Partial local=identity();
    for(std::size_t d=2;d<=height+width;++d){
        int row_one=0,row_two=0,row_three=0;
        if constexpr(Registers){
            if(blockDim.x>32){
                if(lane==31){warp_history[0][d&1][warp]=one;warp_history[1][d&1][warp]=two;warp_history[2][d&1][warp]=three;}
                __syncthreads();
            }
            row_one=__shfl_up_sync(0xffffffffu,one,1);
            row_two=__shfl_up_sync(0xffffffffu,two,1);
            row_three=__shfl_up_sync(0xffffffffu,three,1);
            if(lane==0&&warp>0){row_one=warp_history[0][d&1][warp-1];row_two=warp_history[1][d&1][warp-1];row_three=warp_history[2][d&1][warp-1];}
        }
        const long long c=static_cast<long long>(d)-static_cast<long long>(r);
        int value=0;
        if(r<=height&&c>=1&&c<=static_cast<long long>(width)){
            const std::size_t col=static_cast<std::size_t>(c),i=i0+r-1,v=v0+col-1;
            if(v>i&&v-i<=m){
                const std::size_t j=v-i;
                int before,ur,above,diagonal;
                if constexpr(Registers){
                    before=col==1?border1[r]:one;
                    ur=r==1?upper[col+1]:row_one;
                    above=r==1?upper[col]:(col==1?border1[r-1]:row_two);
                    diagonal=r==1?upper[col-1]:(col==1?border2[r-1]:(col==2?border1[r-1]:row_three));
                }else{
                    before=col==1?border1[r]:rolling[((d-1)%4)*(tile+1)+r];
                    ur=r==1?upper[col+1]:rolling[((d-1)%4)*(tile+1)+r-1];
                    above=r==1?upper[col]:(col==1?border1[r-1]:rolling[((d-2)%4)*(tile+1)+r-1]);
                    diagonal=r==1?upper[col-1]:(col==1?border2[r-1]:(col==2?border1[r-1]:rolling[((d-3)%4)*(tile+1)+r-1]));
                }
                if(i==1){ur=0;above=0;diagonal=0;}
                if(j==1){before=0;diagonal=0;}
                if(j==m)ur=0;
                const int sub=Registers?(row_char==cached_b[col+height-r-1]?scoring.match:scoring.mismatch)
                                       :(a[i-1]==b[j-1]?scoring.match:scoring.mismatch);
                value=max(0,max(diagonal+sub,max(above+scoring.gap,max(before+scoring.gap,ur+scoring.gap))));
                include(local,value,static_cast<unsigned long long>(i-1)*m+j-1);
            }
            // Invalid padding is zero and never contributes a best position.
            if constexpr(!Registers)rolling[(d%4)*(tile+1)+r]=value;
            if(col==width)left1[edge+r]=value;
            if(width>1&&col==width-1)left2[edge+r]=value;
            if(r==height)top[v0+col-1]=value;
        }
        if constexpr(Registers){three=two;two=one;one=value;}
        else __syncthreads();
    }
    if(threadIdx.x==0){left1[edge]=upper[width+1];left2[edge]=upper[width];}
    Partial result;
    if constexpr(Registers)result=shuffle_reduce(local,warp_scratch);
    else result=shared_reduce(local,reduce_scratch);
    if(threadIdx.x==0)partials[blockIdx.x]=combine(partials[blockIdx.x],result);
}
__global__ void finish_results(const Partial* partials,std::size_t count,Partial* output) {
    Partial local=identity();
    for(std::size_t i=threadIdx.x;i<count;i+=blockDim.x) local=combine(local,partials[i]);
    __shared__ Partial scratch[256];
    const Partial result=shared_reduce(local,scratch);
    if(threadIdx.x==0) output[0]=result;
}
std::size_t get_tile() {
    const char* s=std::getenv("SW_TILE_SIZE");
    if(!s) return 32;
    char* end=nullptr;errno=0;const unsigned long n=std::strtoul(s,&end,10);
    if(errno||end==s||*end||n<8||n>256||(n&(n-1))) {
        std::cerr << "CUDA SW_TILE_SIZE must be one of 8,16,32,64,128,256.\n";std::exit(1);
    }
    return n;
}
}
Result align(std::string_view a,std::string_view b,Scoring scoring){
    const char* value=std::getenv("SW_CUDA_MODE");const std::string mode=value?value:"optimized";
    if(mode!="naive"&&mode!="tiled"&&mode!="optimized"){std::cerr<<"Invalid SW_CUDA_MODE.\n";std::exit(1);}
    const std::size_t tile=get_tile(),n=a.size(),m=b.size(),vmax=n+m;
    CUDA_CHECK(cudaFree(nullptr));
    DeviceBuffer<char> da(n),db(m);
    CUDA_CHECK(cudaMemcpy(da.ptr,a.data(),n,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.ptr,b.data(),m,cudaMemcpyHostToDevice));
    const bool naive=mode=="naive";
    const std::size_t nr=(n+tile-1)/tile,nc=(vmax+tile-1)/tile;
    const std::size_t slots=naive?(std::min(n,m)+255)/256:std::min(nr,nc);
    DeviceBuffer<Partial> partials(slots),output(1);
    const std::size_t count1=naive?4*(n+1):vmax+1,count2=naive?1:2*nr*(tile+1);
    DeviceBuffer<int> frontier1(count1),frontier2(count2);
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    initialize<<<static_cast<unsigned>((slots+255)/256),256>>>(partials.ptr,slots);
    CUDA_CHECK(cudaMemsetAsync(frontier1.ptr,0,count1*sizeof(int)));
    if(!naive)CUDA_CHECK(cudaMemsetAsync(frontier2.ptr,0,count2*sizeof(int)));
    if(naive){
        for(std::size_t d=3;d<=2*n+m;++d){
            const std::size_t first=d>m?(d-m+1)/2:1,last=std::min(n,(d-1)/2);
            if(first>last)continue;
            const std::size_t length=last-first+1;
            skew_diagonal_kernel<<<static_cast<unsigned>((length+255)/256),256>>>(da.ptr,db.ptr,n,m,d,first,length,
                frontier1.ptr+(d%4)*(n+1),frontier1.ptr+((d-1)%4)*(n+1),frontier1.ptr+((d-2)%4)*(n+1),frontier1.ptr+((d-3)%4)*(n+1),scoring,partials.ptr);
        }
    }else{
        int* left1=frontier2.ptr;int* left2=frontier2.ptr+nr*(tile+1);
        for(std::size_t d=0;d<nr+nc-1;++d){
            const std::size_t first=d>=nc?d-nc+1:0,last=std::min(d,nr-1),blocks=last-first+1;
            if(mode=="tiled")skew_tile_kernel<false><<<static_cast<unsigned>(blocks),static_cast<unsigned>(tile),(7*tile+8)*sizeof(int)>>>(da.ptr,db.ptr,n,m,tile,d,first,frontier1.ptr,left1,left2,scoring,partials.ptr);
            else skew_tile_kernel<true><<<static_cast<unsigned>(blocks),static_cast<unsigned>(std::max<std::size_t>(32,tile)),(5*tile+4)*sizeof(int)>>>(da.ptr,db.ptr,n,m,tile,d,first,frontier1.ptr,left1,left2,scoring,partials.ptr);
        }
    }
    finish_results<<<1,256>>>(partials.ptr,slots,output.ptr);CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds=0;CUDA_CHECK(cudaEventElapsedTime(&milliseconds,start,stop));
    Partial host;CUDA_CHECK(cudaMemcpy(&host,output.ptr,sizeof(host),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    if(const char* path=std::getenv("SW_CUDA_MEMORY_LOG")){
        std::size_t free_bytes=0,total_bytes=0;CUDA_CHECK(cudaMemGetInfo(&free_bytes,&total_bytes));
        const std::size_t bytes=n+m+(slots+1)*sizeof(Partial)+(count1+count2)*sizeof(int);
        std::ofstream log(path);if(!log){std::cerr<<"Cannot open memory log.\n";std::exit(1);}
        log<<"{\"explicit_device_buffer_bytes\":"<<bytes<<",\"device_used_after_compute_bytes\":"<<total_bytes-free_bytes<<"}\n";
    }
    Result result;result.best=host.best;result.row=host.position/m+1;result.column=host.position%m+1;
    result.checksum=host.checksum;result.seconds=milliseconds/1000.0;return result;
}

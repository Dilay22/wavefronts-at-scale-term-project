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
__global__ void cell_diagonal_kernel(const char* a,const char* b,std::size_t rows,std::size_t columns,
                                     std::size_t d,std::size_t first,std::size_t length,
                                     int* current,const int* previous,const int* older,
                                     Scoring scoring,Partial* partials) {
    const std::size_t k=blockIdx.x*blockDim.x+threadIdx.x;
    Partial local=identity();
    if(k<length) {
        const std::size_t i=first+k,j=d-i;
        const int diagonal=(i==1||j==1)?0:older[i-1];
        const int above=i==1?0:previous[i-1];
        const int left=j==1?0:previous[i];
        const int substitution=a[i-1]==b[j-1]?scoring.match:scoring.mismatch;
        const int score=max(0,max(diagonal+substitution,max(above+scoring.gap,left+scoring.gap)));
        current[i]=score;
        include(local,score,static_cast<unsigned long long>(i-1)*columns+j-1);
    }
    __shared__ Partial scratch[256];
    const Partial result=shared_reduce(local,scratch);
    if(threadIdx.x==0) partials[blockIdx.x]=combine(partials[blockIdx.x],result);
}
// Baseline tiled kernel: three shared-memory anti-diagonals, one thread per row.
__global__ void tile_shared_kernel(const char* a,const char* b,std::size_t rows,std::size_t columns,
                                  std::size_t tile,std::size_t diagonal,std::size_t first_tile_row,
                                  int* top,int* left,Scoring scoring,Partial* partials) {
    extern __shared__ int memory[];
    int* rolling=memory;
    int* upper=rolling+3*(tile+1);
    int* boundary=upper+tile+1;
    const std::size_t tr=first_tile_row+blockIdx.x,tc=diagonal-tr;
    const std::size_t i0=tr*tile+1,j0=tc*tile+1;
    const std::size_t height=min(tile,rows-i0+1),width=min(tile,columns-j0+1);
    const std::size_t edge=tr*(tile+1),r=threadIdx.x+1;
    if(threadIdx.x==0) {upper[0]=left[edge];boundary[0]=left[edge];}
    if(r<=width) upper[r]=top[j0+r-1];
    if(r<=height) boundary[r]=left[edge+r];
    __syncthreads(); // Capture all borders before overwriting global frontier storage.
    Partial local=identity();
    for(std::size_t d=2;d<=height+width;++d) {
        const long long c=static_cast<long long>(d)-static_cast<long long>(r);
        if(r<=height && c>=1 && c<=static_cast<long long>(width)) {
            const std::size_t col=static_cast<std::size_t>(c);
            const int diagonal_value=r==1?upper[col-1]:(col==1?boundary[r-1]:rolling[((d-2)%3)*(tile+1)+r-1]);
            const int above=r==1?upper[col]:rolling[((d-1)%3)*(tile+1)+r-1];
            const int before=col==1?boundary[r]:rolling[((d-1)%3)*(tile+1)+r];
            const int sub=a[i0+r-2]==b[j0+col-2]?scoring.match:scoring.mismatch;
            const int value=max(0,max(diagonal_value+sub,max(above+scoring.gap,before+scoring.gap)));
            rolling[(d%3)*(tile+1)+r]=value;
            if(col==width) left[edge+r]=value;
            if(r==height) top[j0+col-1]=value;
            include(local,value,static_cast<unsigned long long>(i0+r-2)*columns+j0+col-2);
        }
        __syncthreads(); // All cells of this local anti-diagonal must be ready.
    }
    if(threadIdx.x==0) left[edge]=upper[width];
    __shared__ Partial scratch[256];
    const Partial result=shared_reduce(local,scratch);
    if(threadIdx.x==0) partials[blockIdx.x]=combine(partials[blockIdx.x],result);
}
// Further optimization: rolling values in registers, warp shuffles for dependencies,
// cached sequence B in shared memory and A's row character in a register.
__global__ void tile_register_kernel(const char* a,const char* b,std::size_t rows,std::size_t columns,
                                    std::size_t tile,std::size_t diagonal,std::size_t first_tile_row,
                                    int* top,int* left,Scoring scoring,Partial* partials) {
    extern __shared__ int memory[];
    int* upper=memory;
    int* boundary=upper+tile+1;
    int* cached_b=boundary+tile+1;
    __shared__ int warp_previous[2][8],warp_older[2][8];
    __shared__ Partial warp_scratch[8];
    const unsigned lane=threadIdx.x&31,warp=threadIdx.x/32;
    const std::size_t tr=first_tile_row+blockIdx.x,tc=diagonal-tr;
    const std::size_t i0=tr*tile+1,j0=tc*tile+1;
    const std::size_t height=min(tile,rows-i0+1),width=min(tile,columns-j0+1);
    const std::size_t edge=tr*(tile+1),r=threadIdx.x+1;
    if(threadIdx.x==0) {upper[0]=left[edge];boundary[0]=left[edge];}
    if(r<=width) {upper[r]=top[j0+r-1];cached_b[r]=static_cast<int>(b[j0+r-2]);}
    if(r<=height) boundary[r]=left[edge+r];
    const char row_char=r<=height?a[i0+r-2]:'\0';
    __syncthreads();
    int previous=0,older=0;
    Partial local=identity();
    for(std::size_t d=2;d<=height+width;++d) {
        if(blockDim.x>32) {
            // Double-buffered warp borders avoid a second barrier within a step.
            if(lane==31) {warp_previous[d&1][warp]=previous;warp_older[d&1][warp]=older;}
            __syncthreads();
        }
        int above=__shfl_up_sync(0xffffffffu,previous,1);
        int diagonal_value=__shfl_up_sync(0xffffffffu,older,1);
        if(lane==0 && warp>0) {above=warp_previous[d&1][warp-1];diagonal_value=warp_older[d&1][warp-1];}
        const long long c=static_cast<long long>(d)-static_cast<long long>(r);
        int value=0;
        if(r<=height && c>=1 && c<=static_cast<long long>(width)) {
            const std::size_t col=static_cast<std::size_t>(c);
            if(r==1) {above=upper[col];diagonal_value=upper[col-1];}
            else if(col==1) diagonal_value=boundary[r-1];
            const int before=col==1?boundary[r]:previous;
            const int sub=row_char==cached_b[col]?scoring.match:scoring.mismatch;
            value=max(0,max(diagonal_value+sub,max(above+scoring.gap,before+scoring.gap)));
            if(col==width) left[edge+r]=value;
            if(r==height) top[j0+col-1]=value;
            include(local,value,static_cast<unsigned long long>(i0+r-2)*columns+j0+col-2);
        }
        older=previous;previous=value;
    }
    if(threadIdx.x==0) left[edge]=upper[width];
    const Partial result=shuffle_reduce(local,warp_scratch);
    if(threadIdx.x==0) partials[blockIdx.x]=combine(partials[blockIdx.x],result);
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

Result align(std::string_view a,std::string_view b,Scoring scoring) {
    const char* env=std::getenv("SW_CUDA_MODE");
    const std::string mode=env?env:"optimized";
    if(mode!="naive"&&mode!="tiled"&&mode!="optimized") {
        std::cerr<<"SW_CUDA_MODE must be naive, tiled or optimized.\n";std::exit(1);
    }
    const std::size_t tile=get_tile(),n=a.size(),m=b.size();
    CUDA_CHECK(cudaFree(nullptr)); // Context/startup is outside the measured interval.
    DeviceBuffer<char> da(n),db(m);
    CUDA_CHECK(cudaMemcpy(da.ptr,a.data(),n,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.ptr,b.data(),m,cudaMemcpyHostToDevice));
    const bool naive=mode=="naive";
    const std::size_t nr=(n+tile-1)/tile,nc=(m+tile-1)/tile;
    const std::size_t slots=naive?(std::min(n,m)+255)/256:std::min(nr,nc);
    DeviceBuffer<Partial> partials(slots),output(1);
    DeviceBuffer<int> frontier1(naive?3*(n+1):m+1);
    DeviceBuffer<int> frontier2(naive?1:nr*(tile+1));
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    initialize<<<static_cast<unsigned>((slots+255)/256),256>>>(partials.ptr,slots);
    CUDA_CHECK(cudaMemsetAsync(frontier1.ptr,0,(naive?3*(n+1):m+1)*sizeof(int)));
    if(!naive) CUDA_CHECK(cudaMemsetAsync(frontier2.ptr,0,nr*(tile+1)*sizeof(int)));
    if(naive) {
        for(std::size_t d=2;d<=n+m;++d) {
            const std::size_t first=d>m?d-m:1,last=std::min(n,d-1),length=last-first+1;
            cell_diagonal_kernel<<<static_cast<unsigned>((length+255)/256),256>>>(da.ptr,db.ptr,n,m,d,first,length,
                frontier1.ptr+(d%3)*(n+1),frontier1.ptr+((d-1)%3)*(n+1),frontier1.ptr+((d-2)%3)*(n+1),scoring,partials.ptr);
        }
    } else {
        for(std::size_t d=0;d<nr+nc-1;++d) {
            const std::size_t first=d>=nc?d-nc+1:0,last=std::min(d,nr-1),blocks=last-first+1;
            if(mode=="tiled") tile_shared_kernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(tile),5*(tile+1)*sizeof(int)>>>(da.ptr,db.ptr,n,m,tile,d,first,frontier1.ptr,frontier2.ptr,scoring,partials.ptr);
            else tile_register_kernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(std::max<std::size_t>(32,tile)),3*(tile+1)*sizeof(int)>>>(da.ptr,db.ptr,n,m,tile,d,first,frontier1.ptr,frontier2.ptr,scoring,partials.ptr);
        }
    }
    finish_results<<<1,256>>>(partials.ptr,slots,output.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds=0;CUDA_CHECK(cudaEventElapsedTime(&milliseconds,start,stop));
    Partial host;CUDA_CHECK(cudaMemcpy(&host,output.ptr,sizeof(host),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    if(const char* path=std::getenv("SW_CUDA_MEMORY_LOG")) {
        std::size_t free_bytes=0,total_bytes=0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes,&total_bytes));
        const std::size_t explicit_bytes=n+m+(slots+1)*sizeof(Partial)
            +(naive?3*(n+1)+1:m+1+nr*(tile+1))*sizeof(int);
        std::ofstream log(path);
        if(!log) {std::cerr << "Cannot open CUDA memory log.\n";std::exit(1);}
        log << "{\"explicit_device_buffer_bytes\":" << explicit_bytes
            << ",\"device_used_after_compute_bytes\":" << total_bytes-free_bytes
            << ",\"device_total_bytes\":" << total_bytes << "}\n";
    }
    Result result;
    result.best=host.best;result.row=static_cast<std::size_t>(host.position/m+1);
    result.column=static_cast<std::size_t>(host.position%m+1);result.checksum=host.checksum;
    result.seconds=milliseconds/1000.0;return result;
}

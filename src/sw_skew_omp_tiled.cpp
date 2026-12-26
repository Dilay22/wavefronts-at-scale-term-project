#include "alignment.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <omp.h>

namespace {
std::size_t tile_size() {
    const char* s=std::getenv("SW_TILE_SIZE");if(!s)return 64;
    char* end=nullptr;errno=0;const unsigned long value=std::strtoul(s,&end,10);
    if(errno||end==s||*end||value<1||value>4096){std::cerr<<"SW_TILE_SIZE must be 1..4096.\n";std::exit(1);}
    return value;
}
bool better(int score,std::size_t row,std::size_t col,const Result& r){
    return score>r.best||(score==r.best&&(row<r.row||(row==r.row&&col<r.column)));
}
}
Result align(std::string_view a,std::string_view b,Scoring scoring){
    const std::size_t tile=tile_size(),n=a.size(),m=b.size(),vmax=n+m;
    const double start=omp_get_wtime();
    // Shear coordinates: u=i, v=i+j. Rectangular tiles are now acyclic.
    const std::size_t nr=(n+tile-1)/tile,nc=(vmax+tile-1)/tile;
    std::vector<int> top(vmax+1,0),left1(nr*(tile+1),0),left2(left1.size(),0);
    Result result;
    #pragma omp parallel
    {
        Result local;
        std::vector<int> previous(std::min(tile,vmax)+2,0),current(previous.size(),0);
        for(std::size_t d=0;d<nr+nc-1;++d){
            const auto first=static_cast<std::int64_t>(d>=nc?d-nc+1:0);
            const auto last=static_cast<std::int64_t>(std::min(d,nr-1));
            #pragma omp for schedule(static)
            for(std::int64_t r=first;r<=last;++r){
                const std::size_t tr=r,tc=d-tr,i0=tr*tile+1,v0=tc*tile+1;
                const std::size_t height=std::min(tile,n-i0+1),width=std::min(tile,vmax-v0+1);
                const std::size_t edge=tr*(tile+1);
                previous[0]=left2[edge];previous[1]=left1[edge];
                for(std::size_t c=1;c<=width;++c)previous[c+1]=top[v0+c-1];
                const int corner1=previous[width+1],corner2=previous[width];
                const bool empty=v0+width-1<=i0||v0>i0+height-1+m;
                if(empty){
                    for(std::size_t row=1;row<=height;++row){
                        left2[edge+row]=width==1?left1[edge+row]:0;
                        left1[edge+row]=0;
                    }
                    for(std::size_t c=1;c<=width;++c)top[v0+c-1]=0;
                }else{
                    for(std::size_t row=1;row<=height;++row){
                        current[0]=left2[edge+row];current[1]=left1[edge+row];
                        const std::size_t i=i0+row-1;
                        for(std::size_t c=1;c<=width;++c){
                            const std::size_t v=v0+c-1;
                            int value=0;
                            if(v>i&&v-i<=m){
                                const std::size_t j=v-i;
                                const int substitution=a[i-1]==b[j-1]?scoring.match:scoring.mismatch;
                                const int diagonal=(i==1||j==1)?0:previous[c-1];
                                const int above=i==1?0:previous[c];
                                const int before=j==1?0:current[c];
                                const int upper_right=(i==1||j==m)?0:previous[c+1];
                                value=std::max({0,diagonal+substitution,above+scoring.gap,
                                                before+scoring.gap,upper_right+scoring.gap});
                                local.checksum+=static_cast<std::uint32_t>(value);
                                if(better(value,i,j,local)){local.best=value;local.row=i;local.column=j;}
                            }
                            current[c+1]=value; // Padded cells outside 1<=j<=M are zero.
                        }
                        left1[edge+row]=current[width+1];left2[edge+row]=current[width];
                        previous.swap(current);
                    }
                    for(std::size_t c=1;c<=width;++c)top[v0+c-1]=previous[c+1];
                }
                left1[edge]=corner1;left2[edge]=corner2;
            }
            // Implicit barrier between mapped tile diagonals.
        }
        #pragma omp critical
        {
            result.checksum+=local.checksum;
            if(better(local.best,local.row,local.column,result)){result.best=local.best;result.row=local.row;result.column=local.column;}
        }
    }
    result.seconds=omp_get_wtime()-start;return result;
}

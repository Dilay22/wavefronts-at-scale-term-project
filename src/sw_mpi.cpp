#include <mpi.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
struct Scoring { int match, mismatch, gap; };
constexpr Scoring scoring_by_id[] = {{2,-3,-4},{3,-3,-5},{2,-2,-4},{3,-4,-5},
                                    {2,-4,-3},{3,-3,-6},{2,-3,-5},{3,-4,-6}};
std::uint32_t fmix32(std::uint32_t x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
char seq_char(std::uint32_t sid, std::uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}
bool parse(std::string_view s, std::uint32_t& n) {
    const auto r = std::from_chars(s.data(), s.data()+s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data()+s.size();
}
// The ordering is total and associative: maximum score, minimum row, minimum col.
struct Best { std::int64_t score, row, col; };
static_assert(sizeof(Best) == 3*sizeof(std::int64_t));
bool better(const Best& a, const Best& b) {
    return a.score > b.score || (a.score == b.score &&
           (a.row < b.row || (a.row == b.row && a.col < b.col)));
}
void reduce_best(void* input, void* inout, int* count, MPI_Datatype*) {
    const auto* a = static_cast<const Best*>(input);
    auto* b = static_cast<Best*>(inout);
    for (int k=0; k<*count; ++k) if (better(a[k], b[k])) b[k]=a[k];
}
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank=0, ranks=1;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    std::uint32_t n=0,m=0,id=0,bh=128;
    const bool valid=(argc==4 || argc==5) && parse(argv[1],n) && parse(argv[2],m)
        && parse(argv[3],id) && (argc==4 || parse(argv[4],bh))
        && n>0 && m>0 && bh>0 && bh<static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (!valid) {
        if (rank==0) std::cerr << "Usage: sw_mpi N M ID [block_height]\n";
        MPI_Finalize(); return 1;
    }
    const Scoring scoring=scoring_by_id[id%8];
    if (std::min(n,m)>static_cast<std::uint32_t>(std::numeric_limits<int>::max()/scoring.match)) {
        if (rank==0) std::cerr << "Maximum possible score exceeds int range.\n";
        MPI_Finalize(); return 1;
    }
    try {
        const std::size_t width=m/static_cast<unsigned>(ranks)
            + (static_cast<unsigned>(rank)<m%static_cast<unsigned>(ranks));
        const std::size_t offset=static_cast<std::size_t>(rank)*(m/static_cast<unsigned>(ranks))
            + std::min(static_cast<unsigned>(rank),m%static_cast<unsigned>(ranks));
        const std::uint32_t seed=1000u*id+17u;
        std::string a(n,' '),b(width,' ');
        for (std::size_t i=0;i<a.size();++i) a[i]=seq_char(2u*seed,static_cast<std::uint32_t>(i+1));
        for (std::size_t j=0;j<width;++j) b[j]=seq_char(2u*seed+1u,static_cast<std::uint32_t>(offset+j+1));
        MPI_Datatype best_type;
        MPI_Type_contiguous(3,MPI_INT64_T,&best_type);
        MPI_Type_commit(&best_type);
        MPI_Op best_op;
        MPI_Op_create(reduce_best,1,&best_op);
        MPI_Barrier(MPI_COMM_WORLD);
        const double start=MPI_Wtime();
        std::vector<int> previous(width+1,0),current(width+1,0);
        const std::size_t max_height=std::min(n,bh);
        std::vector<int> incoming(max_height+1,0),outgoing(max_height+1,0);
        Best local{0,1,1},global{0,1,1};
        std::uint32_t checksum=0,total_checksum=0;
        // Blocks travel from left rank to right rank. All ranks process rows in order.
        for (std::size_t first=1;first<=n;first+=max_height) {
            const std::size_t height=std::min(max_height,static_cast<std::size_t>(n)-first+1);
            const int count=static_cast<int>(height+1);
            if (rank>0) MPI_Recv(incoming.data(),count,MPI_INT,rank-1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            previous[0]=incoming[0];
            // Corner H[first-1][last_local_column] is needed by the next rank.
            outgoing[0]=previous[width];
            for (std::size_t r=1;r<=height;++r) {
                const std::size_t i=first+r-1;
                current[0]=incoming[r];
                for (std::size_t j=1;j<=width;++j) {
                    const int substitution=a[i-1]==b[j-1]?scoring.match:scoring.mismatch;
                    const int score=std::max({0,previous[j-1]+substitution,
                                              previous[j]+scoring.gap,current[j-1]+scoring.gap});
                    current[j]=score;
                    checksum+=static_cast<std::uint32_t>(score);
                    const Best candidate{score,static_cast<std::int64_t>(i),static_cast<std::int64_t>(offset+j)};
                    if (better(candidate,local)) local=candidate;
                }
                outgoing[r]=current[width];
                previous.swap(current);
            }
            // Blocking send keeps the outgoing buffer valid. No communication cycle.
            if (rank+1<ranks) MPI_Send(outgoing.data(),count,MPI_INT,rank+1,0,MPI_COMM_WORLD);
        }
        MPI_Reduce(&checksum,&total_checksum,1,MPI_UINT32_T,MPI_SUM,0,MPI_COMM_WORLD);
        MPI_Reduce(&local,&global,1,best_type,best_op,0,MPI_COMM_WORLD);
        const double local_seconds=MPI_Wtime()-start;
        double seconds=0;
        MPI_Reduce(&local_seconds,&seconds,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        if (rank==0) std::cout << "best=" << global.score << " i=" << global.row << " j=" << global.col
            << " checksum=" << total_checksum << " time=" << std::fixed << std::setprecision(9) << seconds << '\n';
        MPI_Op_free(&best_op);MPI_Type_free(&best_type);
        MPI_Finalize();return 0;
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD,2);return 2;
    }
}

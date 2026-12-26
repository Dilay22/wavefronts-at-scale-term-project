#include <mpi.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank=0,size=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(size!=2){if(rank==0)std::cerr<<"Ping-pong requires exactly two ranks.\n";MPI_Finalize();return 1;}
    std::vector<unsigned char> buffer(16*1024*1024,42);
    if(rank==0)std::cout<<"bytes,run,iterations,one_way_seconds\n";
    for(int power=0;power<=24;++power){
        const int bytes=1<<power;
        const int iterations=std::clamp((64*1024*1024)/bytes,4,1000);
        for(int run=1;run<=5;++run){
            for(int k=0;k<3;++k){
                if(rank==0){MPI_Send(buffer.data(),bytes,MPI_BYTE,1,1,MPI_COMM_WORLD);MPI_Recv(buffer.data(),bytes,MPI_BYTE,1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);}
                else {MPI_Recv(buffer.data(),bytes,MPI_BYTE,0,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);MPI_Send(buffer.data(),bytes,MPI_BYTE,0,1,MPI_COMM_WORLD);}
            }
            MPI_Barrier(MPI_COMM_WORLD);
            const double start=MPI_Wtime();
            for(int k=0;k<iterations;++k){
                if(rank==0){MPI_Send(buffer.data(),bytes,MPI_BYTE,1,1,MPI_COMM_WORLD);MPI_Recv(buffer.data(),bytes,MPI_BYTE,1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);}
                else {MPI_Recv(buffer.data(),bytes,MPI_BYTE,0,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);MPI_Send(buffer.data(),bytes,MPI_BYTE,0,1,MPI_COMM_WORLD);}
            }
            if(rank==0)std::cout<<bytes<<','<<run<<','<<iterations<<','<<std::setprecision(12)<<(MPI_Wtime()-start)/(2*iterations)<<'\n';
        }
    }
    MPI_Finalize();return 0;
}

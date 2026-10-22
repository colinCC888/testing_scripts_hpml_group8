/* STREAM-style effective bandwidth, not a memory-controller traffic counter. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <math.h>
#define N (16*1024*1024)
static volatile double read_sink;
int main(void) {
    double *a=aligned_alloc(64,(size_t)N*sizeof(double));
    double *b=aligned_alloc(64,(size_t)N*sizeof(double));
    double *c=aligned_alloc(64,(size_t)N*sizeof(double));
    if(!a||!b||!c)return 2;
    #pragma omp parallel for
    for(size_t i=0;i<N;i++){a[i]=1.;b[i]=2.;c[i]=0.;}
    double checksum=0.;
    for(int rep=0;rep<9;rep++) {
        double start=omp_get_wtime(),sum=0.;
        #pragma omp parallel for reduction(+:sum)
        for(size_t i=0;i<N;i++)sum+=a[i];
        double elapsed=omp_get_wtime()-start;checksum+=sum;read_sink=sum;
        if(rep)printf("{\"threads\":%d,\"kind\":\"read\",\"repeat\":%d,\"bytes\":%zu,\"seconds\":%.9f,\"gb_per_s\":%.6f}\n",omp_get_max_threads(),rep,(size_t)N*8,elapsed,(double)N*8/elapsed/1e9);
        start=omp_get_wtime();
        #pragma omp parallel for
        for(size_t i=0;i<N;i++)c[i]=a[i];
        elapsed=omp_get_wtime()-start;
        if(rep)printf("{\"threads\":%d,\"kind\":\"copy\",\"repeat\":%d,\"bytes\":%zu,\"seconds\":%.9f,\"gb_per_s\":%.6f}\n",omp_get_max_threads(),rep,(size_t)N*16,elapsed,(double)N*16/elapsed/1e9);
        start=omp_get_wtime();
        #pragma omp parallel for
        for(size_t i=0;i<N;i++)a[i]=b[i]+3.*c[i];
        elapsed=omp_get_wtime()-start;
        if(rep)printf("{\"threads\":%d,\"kind\":\"triad\",\"repeat\":%d,\"bytes\":%zu,\"seconds\":%.9f,\"gb_per_s\":%.6f}\n",omp_get_max_threads(),rep,(size_t)N*24,elapsed,(double)N*24/elapsed/1e9);
    }
    if(fabs(checksum-((double)N*19673.))>.1||fabs(a[N/2]-39365.)>.1)return 3;
    free(a);free(b);free(c);return 0;
}

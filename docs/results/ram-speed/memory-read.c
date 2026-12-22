// read bandwidth: threads sum 64-byte lines of a 4 GB buffer
#include <immintrin.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static char *b; static size_t N=(size_t)3<<30; static int T;
static void *w(void *p){long t=(long)p;size_t a=N/T*t,e=a+N/T;__m512i s=_mm512_setzero_si512();
for(int r=0;r<3;r++)for(size_t i=a;i<e;i+=64)s=_mm512_xor_si512(s,_mm512_load_si512(b+i));volatile long x=_mm512_reduce_add_epi64(s);(void)x;return 0;}
int main(){b=aligned_alloc(64,N);for(size_t i=0;i<N;i+=64)b[i]=i>>6;for(T=1;T<=4;T*=2){struct timespec x,y;pthread_t h[4];clock_gettime(CLOCK_MONOTONIC,&x);
for(long t=0;t<T;t++)pthread_create(h+t,0,w,(void*)t);for(int t=0;t<T;t++)pthread_join(h[t],0);clock_gettime(CLOCK_MONOTONIC,&y);
printf("%d threads %.1f GB/s\n",T,3.0*N/1e9/((y.tv_sec-x.tv_sec)+(y.tv_nsec-x.tv_nsec)/1e9));}}

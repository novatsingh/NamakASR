// Compare every native 4-bit tile with the independently expanded v1 image.
// Supply the v1 and v2 checkpoints as positional arguments.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
static void fail(const char *reason){fprintf(stderr,"%s\n",reason);exit(1);}
#include "ops.h"
static const int model_bytes=69877120;
#include "model_image.h"
#include "cpu.h"
#include "namak_tensor.h"
#include "w4_x86.h"
int main(int argc,char **argv){
    if(argc!=3)return 2;
    FILE *legacy=fopen(argv[1],"rb"), *direct=fopen(argv[2],"rb");
    unsigned char *ref=malloc(69877120),*image=malloc(W4_BYTES);
    uint32_t crc;
    const int model_length=69877120;
    if(!legacy||!direct||!ref||!image||!expand_image(legacy,ref,&crc)||
       fread(image,1,W4_BYTES,direct)!=W4_BYTES||fgetc(direct)!=EOF)fail("Failed to read test models");
    w4_init();
    unsigned char buf[16*1920];
    int count=0,prev=64;
    __builtin_cpu_init();
    for(int i=0;i<W4_COUNT;i++){
        Mat m=compact_matrices[i];
        Job job={.m=m,.model=image};
        w4_resolve(&job);
        if(memcmp(ref+prev,image+image_offset(prev),m.w-prev))fail("Metadata mismatch");
        prev=m.s;
        if(!job.group){
            if(memcmp(ref+m.w,image+job.m.w,m.k*m.n))fail("Q8 mismatch");
            continue;
        }
        for(int col=0;col<m.n;col+=16){
            unsigned char *expected=ref+m.w+col*m.k;
            w4_scalar(&job,col,(signed char*)buf);
            if(memcmp(expected,buf,m.k*16))fail("Scalar tile mismatch");
            w4_decode256(&job,col,(signed char*)buf);
            if(memcmp(expected,buf,m.k*16))fail("AVX2 tile mismatch");
            if(__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512bw")){
                w4_decode512(&job,col,(signed char*)buf);
                if(memcmp(expected,buf,m.k*16))fail("AVX512 tile mismatch");
            }
            count++;
        }
    }
    if(memcmp(ref+prev,image+image_offset(prev),model_length-prev))fail("Decoder mismatch");
    printf("%d packed tiles and all unchanged weights matched\n",count);
    return 0;
}

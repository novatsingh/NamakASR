// Layout of the immutable NAK4v2 image. Only the encoder weight regions differ
// from the original byte offsets. The small prefix table is built once.
#pragma once
#include "compact_layout.h"
enum { W4_BYTES=39989248, W4_COUNT=sizeof compact_matrices/sizeof(Mat) };
#define W4_CRC 1373017061U
static int w4_active, w4_saved[W4_COUNT+1];

static inline int w4_group(int offset){
    if(offset<757888 || offset>66451520)return 0;
    return offset<19161536 || offset>62378752 ? 1 : 2;
}
static void w4_init(void){
    for(int i=0;i<(int)W4_COUNT;i++){
        Mat m=compact_matrices[i];
        int g=w4_group(m.w);
        w4_saved[i+1]=w4_saved[i]+(g ? m.k*m.n/2-16*m.n/g : 0);
    }
    w4_active=1;
}
static inline int w4_index(int offset){
    int lo=0,hi=W4_COUNT;
    while(lo<hi){
        int mid=(lo+hi)/2;
        if(compact_matrices[mid].w<offset)lo=mid+1;
        else hi=mid;
    }
    return lo;
}
static inline int image_offset(int o){
    if(!w4_active)return o;
    if(o>=66451584)return o-w4_saved[W4_COUNT];
    return o-w4_saved[w4_index(o)];
}
static inline void w4_resolve(Job *a){
    if(!w4_active)return;
    Mat *m=&a->m;
    int index=w4_index(m->w);
    a->group=w4_group(m->w);
    m->w-=w4_saved[index];
    int delta=w4_saved[index+1];
    m->s-=delta;
    m->sum-=delta;
    m->bias-=delta;
}

// The scalar reader is also used by the portable backends. Each byte
// represents two exact codebook indices. A tile holds 16 output channels.
static inline void w4_scalar(const Job *a,int col,signed char *out){
    Mat m=a->m;
    int g=a->group;
    const unsigned char *lut=a->model+m.w+col*16/g;
    const unsigned char *src=a->model+m.w+m.n*16/g+col*m.k/2;
    for(int j=0;j<m.k;j+=16,src+=128){
        for(int c=0;c<16;c++){
            const unsigned char *table=lut+((c%4)/g*4+c/4)*16;
            const unsigned char *p=src+(c%2)*64+(c/4)*16;
            for(int x=0;x<16;x++)
                out[(j+x)/4*64+c*4+x%4]=(signed char)table[(p[x]>>(c&2?4:0))&15];
        }
    }
}

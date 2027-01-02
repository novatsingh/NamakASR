// Four signed activations per output channel, 16 interleaved channels per tile.
// Reuse a weight tile for four consecutive rows. All paths accumulate in int32.
#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
#define DISPATCH_AVX
#endif
#if defined(__AVX2__) || defined(__SSSE3__) || defined(DISPATCH_AVX)
#include <immintrin.h>
#if defined(__AVX2__) || defined(DISPATCH_AVX)
typedef __m256i Vec;
#define LANES 8
#define LOAD(p) _mm256_loadu_si256((const Vec*)(p))
#define ZERO() _mm256_setzero_si256()
#define DUP(x) _mm256_set1_epi32(x)
#define ADD(a,b) _mm256_add_epi32(a,b)
#define DOT(w,q) _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(q,w)),_mm256_set1_epi16(1))
#else
typedef __m128i Vec;
#define LANES 4
#define LOAD(p) _mm_loadu_si128((const Vec*)(p))
#define ZERO() _mm_setzero_si128()
#define DUP(x) _mm_set1_epi32(x)
#define ADD(a,b) _mm_add_epi32(a,b)
#define DOT(w,q) _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w),_mm_sign_epi8(q,w)),_mm_set1_epi16(1))
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
typedef int32x4_t Vec;
#define LANES 4
#define LOAD(p) vreinterpretq_s32_s8(vld1q_s8(p))
#define ZERO() vdupq_n_s32(0)
#define DUP(x) vdupq_n_s32(x)
#define ADD(a,b) vaddq_s32(a,b)
static inline Vec DOT(Vec w,Vec q){
    int8x16_t x=vreinterpretq_s8_s32(w),y=vreinterpretq_s8_s32(q);
#ifdef __ARM_FEATURE_DOTPROD
    return vdotq_s32(ZERO(),x,y);
#else
    return vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(x),vget_low_s8(y))),
                      vpaddlq_s16(vmull_high_s8(x,y)));
#endif
}
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
typedef v128_t Vec;
#define LANES 4
#define LOAD(p) wasm_v128_load(p)
#define ZERO() wasm_i32x4_splat(0)
#define DUP(x) wasm_i32x4_splat(x)
#define ADD(a,b) wasm_i32x4_add(a,b)
static inline Vec DOT(Vec w,Vec q){
    Vec l=wasm_i16x8_extmul_low_i8x16(w,q), h=wasm_i16x8_extmul_high_i8x16(w,q);
    return wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(
        wasm_i16x8_shuffle(l,h,0,1,4,5,8,9,12,13),
        wasm_i16x8_shuffle(l,h,2,3,6,7,10,11,14,15)));
}
#endif

#ifdef DISPATCH_AVX
__attribute__((target("avx2"))) static void project_fast(Job *a){
#else
static void project(Job *a){
#endif
    const Mat m=a->m;
    const float *bias=wt(a,m.bias), *scale_w=wt(a,m.s);
    // Quantize once into the encoder arena, then reuse each decoded output
    // tile for all the rows in this projection.
    int8_t *bank=(int8_t*)a->qx;
    for(int i=0;i<a->rows;i++){
        const float *x=a->x+i*m.k;
        float peak=1e-7f;
        for(int k=0;k<m.k;k++)peak=fmaxf(peak,fabsf(x[k]));
        a->scale[i]=peak/63.f;
        float inv=63.f/peak;
        for(int k=0;k<m.k;k++)bank[i*m.k+k]=(int8_t)nearbyintf(x[k]*inv);
    }
    for(int col=0;col<m.n;col+=16){
        int8_t tile[16*1920];
        const int8_t *weights;
        if(a->group){
            if(m.k>1920)fail("Unsupported W4 width");
            w4_scalar(a,col,tile);
            weights=tile;
        }else weights=(const int8_t*)(a->model+m.w+col*m.k);
        for(int base=0;base<a->rows;base+=4){
            int nr=imin(4,a->rows-base);
            const int8_t *w=weights;
            int sum[4][16]={0};
#ifdef LANES
            Vec acc[4][16/LANES];
            memset(acc,0,sizeof acc);
            for(int k=0;k<m.k;k+=4,w+=64){
                Vec tile[16/LANES];
                for(int j=0;j<16/LANES;j++)tile[j]=LOAD(w+j*LANES*4);
                for(int r=0;r<nr;r++){
                    int word;memcpy(&word,bank+(base+r)*m.k+k,4);
                    Vec q=DUP(word);
                    for(int j=0;j<16/LANES;j++)acc[r][j]=ADD(acc[r][j],DOT(tile[j],q));
                }
            }
            memcpy(sum,acc,sizeof sum);
#else
            for(int k=0;k<m.k;k+=4,w+=64)for(int r=0;r<nr;r++){
                const int8_t *q=bank+(base+r)*m.k+k;
                for(int j=0;j<16;j++)sum[r][j]+=q[0]*w[4*j]+q[1]*w[4*j+1]+q[2]*w[4*j+2]+q[3]*w[4*j+3];
            }
#endif
            for(int r=0;r<nr;r++){
                float *y=a->y+(base+r)*m.n+col;
                for(int j=0;j<16;j++){
                    float z=bias[col+j]+sum[r][j]*(scale_w[col+j]*a->scale[base+r]);
                    y[j]=a->u?y[j]+z:z;
                }
            }
        }
    }
}

#ifdef DISPATCH_AVX
#include "scalar.h"
static void project(Job *a){
    if(__builtin_cpu_supports("avx2"))project_fast(a);
    else project_scalar(a);
}
#endif

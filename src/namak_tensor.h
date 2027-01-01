// NAMAK x86 tensor backend. Row-major output. Signed weights are packed
// [N/16,K/4,16,4]. K is divisible by four and N by sixteen.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stddef.h>
// For 1..16 rows, positive strides, non-overlapping outputs.
static inline void namak_f32_axpy(float *restrict out,const float *restrict in,float gain,int n){
 int j=0;__m256 w=_mm256_set1_ps(gain);
 for(;j+8<=n;j+=8)_mm256_storeu_ps(out+j,_mm256_fmadd_ps(w,_mm256_loadu_ps(in+j),_mm256_loadu_ps(out+j)));
 for(;j<n;j++)out[j]=fmaf(in[j],gain,out[j]);
}
static inline void namak_pack_f16(uint16_t *d,const float*x,int n){
 int j=0;for(;j+8<=n;j+=8)_mm_storeu_si128((__m128i*)(d+j),_mm256_cvtps_ph(_mm256_loadu_ps(x+j),0));
 for(;j<n;j++)d[j]=_cvtss_sh(x[j],0);
}
static inline void namak_unpack_f16(float *d,const uint16_t*x,int n){
 int j=0;for(;j+8<=n;j+=8)_mm256_storeu_ps(d+j,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x+j))));
 for(;j<n;j++)d[j]=_cvtsh_ss(x[j]);
}
// Y = A * B + bias [+ Y], half-precision weights optional, FP32 accumulation.
static void namak_gemm_f32(int m,int n,int k,const float*a,const void*b,const float*bias,float*y,int half,int add){
 for(int i=0;i<m;i++){
  int j=0;
  for(;j+8<=n;j+=8){
   __m256 acc=_mm256_loadu_ps(bias+j);
   for(int r=0;r<k;r++){
    size_t p=(size_t)r*n+j;
    __m256 vals=half?_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)((const uint16_t*)b+p))):_mm256_loadu_ps((const float*)b+p);
    acc=_mm256_fmadd_ps(_mm256_set1_ps(a[i*k+r]),vals,acc);
   }
   if(add)acc=_mm256_add_ps(acc,_mm256_loadu_ps(y+i*n+j));
   _mm256_storeu_ps(y+i*n+j,acc);
  }
  for(;j<n;j++){
   float s=bias[j];
   for(int r=0;r<k;r++)s=fmaf(a[i*k+r],half?_cvtsh_ss(((const uint16_t*)b)[r*n+j]):((const float*)b)[r*n+j],s);
   y[i*n+j]=s+(add?y[i*n+j]:0);
  }
 }
}
// Quantized matmul with zero-point correction, per-row & per-channel
// rescaling, bias and residual writeback. Call only on AVX512 VNNI.
#if !defined(_WIN32)
#if defined(__clang__) && __clang_major__ >= 18
#define NAMAK512 __attribute__((target("avx512f,avx512bw,avx512vnni,evex512")))
#else
#define NAMAK512 __attribute__((target("avx512f,avx512bw,avx512vnni")))
#endif
NAMAK512 static void namak_q8x16(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i v4_0=base0;
 __m512i v5_0=base0;
 __m512i v6_0=base0;
 __m512i v7_0=base0;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  int u4;memcpy(&u4,q+4*k+j,4);__m512i x4=_mm512_set1_epi32(u4);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_0):"v"(x4),"v"(w0));
  int u5;memcpy(&u5,q+5*k+j,4);__m512i x5=_mm512_set1_epi32(u5);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_0):"v"(x5),"v"(w0));
  int u6;memcpy(&u6,q+6*k+j,4);__m512i x6=_mm512_set1_epi32(u6);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_0):"v"(x6),"v"(w0));
  int u7;memcpy(&u7,q+7*k+j,4);__m512i x7=_mm512_set1_epi32(u7);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_0):"v"(x7),"v"(w0));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[4])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[5])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[6])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[7])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q8x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i v4_0=base0;
 __m512i v5_0=base0;
 __m512i v6_0=base0;
 __m512i v7_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 __m512i v2_1=base1;
 __m512i v3_1=base1;
 __m512i v4_1=base1;
 __m512i v5_1=base1;
 __m512i v6_1=base1;
 __m512i v7_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_1):"v"(x2),"v"(w1));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_1):"v"(x3),"v"(w1));
  int u4;memcpy(&u4,q+4*k+j,4);__m512i x4=_mm512_set1_epi32(u4);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_0):"v"(x4),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_1):"v"(x4),"v"(w1));
  int u5;memcpy(&u5,q+5*k+j,4);__m512i x5=_mm512_set1_epi32(u5);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_0):"v"(x5),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_1):"v"(x5),"v"(w1));
  int u6;memcpy(&u6,q+6*k+j,4);__m512i x6=_mm512_set1_epi32(u6);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_0):"v"(x6),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_1):"v"(x6),"v"(w1));
  int u7;memcpy(&u7,q+7*k+j,4);__m512i x7=_mm512_set1_epi32(u7);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_0):"v"(x7),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_1):"v"(x7),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[4])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[5])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[6])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[7])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[2])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[3])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[4])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[5])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[6])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[7])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q8x48(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i v4_0=base0;
 __m512i v5_0=base0;
 __m512i v6_0=base0;
 __m512i v7_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 __m512i v2_1=base1;
 __m512i v3_1=base1;
 __m512i v4_1=base1;
 __m512i v5_1=base1;
 __m512i v6_1=base1;
 __m512i v7_1=base1;
 __m512i base2=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+32));
 __m512i v0_2=base2;
 __m512i v1_2=base2;
 __m512i v2_2=base2;
 __m512i v3_2=base2;
 __m512i v4_2=base2;
 __m512i v5_2=base2;
 __m512i v6_2=base2;
 __m512i v7_2=base2;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  __m512i w2=_mm512_loadu_si512(w+32*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_2):"v"(x0),"v"(w2));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_2):"v"(x1),"v"(w2));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_1):"v"(x2),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_2):"v"(x2),"v"(w2));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_1):"v"(x3),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_2):"v"(x3),"v"(w2));
  int u4;memcpy(&u4,q+4*k+j,4);__m512i x4=_mm512_set1_epi32(u4);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_0):"v"(x4),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_1):"v"(x4),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_2):"v"(x4),"v"(w2));
  int u5;memcpy(&u5,q+5*k+j,4);__m512i x5=_mm512_set1_epi32(u5);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_0):"v"(x5),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_1):"v"(x5),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_2):"v"(x5),"v"(w2));
  int u6;memcpy(&u6,q+6*k+j,4);__m512i x6=_mm512_set1_epi32(u6);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_0):"v"(x6),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_1):"v"(x6),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_2):"v"(x6),"v"(w2));
  int u7;memcpy(&u7,q+7*k+j,4);__m512i x7=_mm512_set1_epi32(u7);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_0):"v"(x7),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_1):"v"(x7),"v"(w1));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_2):"v"(x7),"v"(w2));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[4])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[5])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[6])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[7])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[2])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[3])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[4])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[5])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[6])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[7])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc2=_mm512_loadu_ps(scale+32),b2=_mm512_loadu_ps(bias+32);
 {float *dst=y+0*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[0])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[1])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[2])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[3])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[4])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[5])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[6])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+32;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_2),_mm512_mul_ps(sc2,_mm512_set1_ps(row[7])),b2);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q12x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i v4_0=base0;
 __m512i v5_0=base0;
 __m512i v6_0=base0;
 __m512i v7_0=base0;
 __m512i v8_0=base0;
 __m512i v9_0=base0;
 __m512i v10_0=base0;
 __m512i v11_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 __m512i v2_1=base1;
 __m512i v3_1=base1;
 __m512i v4_1=base1;
 __m512i v5_1=base1;
 __m512i v6_1=base1;
 __m512i v7_1=base1;
 __m512i v8_1=base1;
 __m512i v9_1=base1;
 __m512i v10_1=base1;
 __m512i v11_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_1):"v"(x2),"v"(w1));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_1):"v"(x3),"v"(w1));
  int u4;memcpy(&u4,q+4*k+j,4);__m512i x4=_mm512_set1_epi32(u4);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_0):"v"(x4),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_1):"v"(x4),"v"(w1));
  int u5;memcpy(&u5,q+5*k+j,4);__m512i x5=_mm512_set1_epi32(u5);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_0):"v"(x5),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_1):"v"(x5),"v"(w1));
  int u6;memcpy(&u6,q+6*k+j,4);__m512i x6=_mm512_set1_epi32(u6);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_0):"v"(x6),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_1):"v"(x6),"v"(w1));
  int u7;memcpy(&u7,q+7*k+j,4);__m512i x7=_mm512_set1_epi32(u7);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_0):"v"(x7),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_1):"v"(x7),"v"(w1));
  int u8;memcpy(&u8,q+8*k+j,4);__m512i x8=_mm512_set1_epi32(u8);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v8_0):"v"(x8),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v8_1):"v"(x8),"v"(w1));
  int u9;memcpy(&u9,q+9*k+j,4);__m512i x9=_mm512_set1_epi32(u9);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v9_0):"v"(x9),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v9_1):"v"(x9),"v"(w1));
  int u10;memcpy(&u10,q+10*k+j,4);__m512i x10=_mm512_set1_epi32(u10);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v10_0):"v"(x10),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v10_1):"v"(x10),"v"(w1));
  int u11;memcpy(&u11,q+11*k+j,4);__m512i x11=_mm512_set1_epi32(u11);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v11_0):"v"(x11),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v11_1):"v"(x11),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[4])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[5])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[6])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[7])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+8*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v8_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[8])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+9*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v9_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[9])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+10*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v10_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[10])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+11*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v11_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[11])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[2])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[3])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[4])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[5])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[6])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[7])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+8*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v8_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[8])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+9*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v9_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[9])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+10*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v10_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[10])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+11*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v11_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[11])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q12x16(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i v4_0=base0;
 __m512i v5_0=base0;
 __m512i v6_0=base0;
 __m512i v7_0=base0;
 __m512i v8_0=base0;
 __m512i v9_0=base0;
 __m512i v10_0=base0;
 __m512i v11_0=base0;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  int u4;memcpy(&u4,q+4*k+j,4);__m512i x4=_mm512_set1_epi32(u4);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v4_0):"v"(x4),"v"(w0));
  int u5;memcpy(&u5,q+5*k+j,4);__m512i x5=_mm512_set1_epi32(u5);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v5_0):"v"(x5),"v"(w0));
  int u6;memcpy(&u6,q+6*k+j,4);__m512i x6=_mm512_set1_epi32(u6);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v6_0):"v"(x6),"v"(w0));
  int u7;memcpy(&u7,q+7*k+j,4);__m512i x7=_mm512_set1_epi32(u7);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v7_0):"v"(x7),"v"(w0));
  int u8;memcpy(&u8,q+8*k+j,4);__m512i x8=_mm512_set1_epi32(u8);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v8_0):"v"(x8),"v"(w0));
  int u9;memcpy(&u9,q+9*k+j,4);__m512i x9=_mm512_set1_epi32(u9);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v9_0):"v"(x9),"v"(w0));
  int u10;memcpy(&u10,q+10*k+j,4);__m512i x10=_mm512_set1_epi32(u10);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v10_0):"v"(x10),"v"(w0));
  int u11;memcpy(&u11,q+11*k+j,4);__m512i x11=_mm512_set1_epi32(u11);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v11_0):"v"(x11),"v"(w0));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+4*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v4_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[4])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+5*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v5_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[5])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+6*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v6_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[6])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+7*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v7_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[7])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+8*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v8_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[8])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+9*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v9_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[9])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+10*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v10_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[10])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+11*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v11_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[11])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
// Compute several rows together. The reductions visit the same time positions
// in the same order as the scalar implementation. Only output lanes change.
NAMAK512 static void namak_mix12_z(const float *v,const float *p,float *y,int t,int n,int h){
 for(int m=0;m<h;m++){
  for(int i=0;i<t;i+=12){
   int count=t-i<12?t-i:12;
   __m512 z[12];
   for(int a=0;a<12;a++)z[a]=_mm512_setzero_ps();
   const float *w[12];
   for(int a=0;a<12;a++)w[a]=p+(m*t+i+(a<count?a:0))*t;
   for(int j=0;j<t;j++){
    __m512 u=_mm512_maskz_loadu_ps(4095,v+j*n+m*12);
    #pragma GCC unroll 12
    for(int a=0;a<12;a++)z[a]=_mm512_fmadd_ps(_mm512_set1_ps(w[a][j]),u,z[a]);
   }
   for(int a=0;a<count;a++)_mm512_mask_storeu_ps(y+(i+a)*n+m*12,4095,z[a]);
  }
 }
}
NAMAK512 static void namak_wide_z(const float *v,const float *p,float *y,int t,int n){
 for(int i=0;i<t;i+=8){
  int count=t-i<8?t-i:8;
  const float *w[8];
  for(int a=0;a<8;a++)w[a]=p+(i+(a<count?a:0))*t;
  for(int k=0;k<n;k+=48){
   __m512 z[8][3];
   for(int a=0;a<8;a++)for(int d=0;d<3;d++)z[a][d]=_mm512_setzero_ps();
   for(int j=0;j<t;j++){
    __m512 x=_mm512_loadu_ps(v+j*n+k),b=_mm512_loadu_ps(v+j*n+k+16),c=_mm512_loadu_ps(v+j*n+k+32);
    #pragma GCC unroll 8
    for(int a=0;a<8;a++){
     __m512 u=_mm512_set1_ps(w[a][j]);
     z[a][0]=_mm512_fmadd_ps(u,x,z[a][0]);
     z[a][1]=_mm512_fmadd_ps(u,b,z[a][1]);
     z[a][2]=_mm512_fmadd_ps(u,c,z[a][2]);
    }
   }
   for(int a=0;a<count;a++)for(int d=0;d<3;d++)_mm512_storeu_ps(y+(i+a)*n+k+16*d,z[a][d]);
  }
 }
}
#endif
// Group eight query rows. Retain temporal accumulation order.
static inline void namak_attention12(const float *restrict v,const float *restrict p,float *restrict out,int t,int n,int h){
 for(int head=0;head<h;head++){
  int i=0;
  for(;i+8<=t;i+=8){
   __m256 lo[8]; __m128 hi[8];
   for(int a=0;a<8;a++){lo[a]=_mm256_setzero_ps();hi[a]=_mm_setzero_ps();}
   const float*w=p+((size_t)head*t+i)*t;
   for(int j=0;j<t;j++){
    const float*in=v+j*n+head*12;
    __m256 x=_mm256_loadu_ps(in); __m128 z=_mm_loadu_ps(in+8);
    #pragma GCC unroll 8
    for(int a=0;a<8;a++){
     __m256 b=_mm256_set1_ps(w[a*t+j]);
     lo[a]=_mm256_fmadd_ps(x,b,lo[a]);hi[a]=_mm_fmadd_ps(z,_mm256_castps256_ps128(b),hi[a]);
    }
   }
   for(int a=0;a<8;a++){
    float *d=out+(i+a)*n+head*12;_mm256_storeu_ps(d,lo[a]);_mm_storeu_ps(d+8,hi[a]);
   }
  }
  for(;i<t;i++){
   float *d=out+i*n+head*12;memset(d,0,12*sizeof(float));
   for(int j=0;j<t;j++)namak_f32_axpy(d,v+j*n+head*12,p[(head*t+i)*t+j],12);
  }
 }
}
static inline void namak_mixwide(const float *restrict v,const float *restrict p,float *restrict out,int t,int n){
 for(int i=0;i<t;i+=4){
  int lanes=t-i<4?t-i:4;
  for(int l=0;l<n;l+=24){
   __m256 s[4][3];
   for(int a=0;a<4;a++)for(int d=0;d<3;d++)s[a][d]=_mm256_setzero_ps();
   for(int j=0;j<t;j++){
    __m256 x[3];for(int d=0;d<3;d++)x[d]=_mm256_loadu_ps(v+j*n+l+8*d);
    #pragma GCC unroll 4
    for(int a=0;a<4;a++){
     __m256 b=_mm256_set1_ps(p[(i+(a<lanes?a:0))*t+j]);
     for(int d=0;d<3;d++)s[a][d]=_mm256_fmadd_ps(x[d],b,s[a][d]);
    }
   }
   for(int a=0;a<lanes;a++)for(int d=0;d<3;d++)_mm256_storeu_ps(out+(i+a)*n+l+8*d,s[a][d]);
  }
 }
}

// General signed row-major matrix x transposed matrix. Exact int32 reductions
// for K <= 131071. Unlike pmaddubsw this accepts the full signed range.
static int namak_i8_nt(int m,int n,int k,const int8_t *x,const int8_t*w,int32_t*y){
 if(k<0||k>131071||m<0||n<0)return -1;
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){
  const int8_t *a=x+(size_t)i*k,*b=w+(size_t)j*k;
  __m256i acc=_mm256_setzero_si256();
  int p=0;
  for(;p+16<=k;p+=16){
   __m256i v=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a+p)));
   __m256i u=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+p)));
   acc=_mm256_add_epi32(acc,_mm256_madd_epi16(v,u));
  }
  int32_t lanes[8];_mm256_storeu_si256((__m256i*)lanes,acc);
  int32_t s=0;
  for(int q=0;q<8;q++)s+=lanes[q];
  for(;p<k;p++)s+=a[p]*b[p];
  y[(size_t)i*n+j]=s;
 }
 return 0;
}

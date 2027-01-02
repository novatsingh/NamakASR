#include "namak_tensor.h"
#ifndef _WIN32
NAMAK512 static __m512 activation16(float *d,const float *x,int n,int left,int track){
 __m512 peak=_mm512_set1_ps(1e-7f);
 const __m512i even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
 const __m512i odd=_mm512_add_epi32(even,_mm512_set1_epi32(1));
 for(int i=0;i<n;i+=16){
  __m512 v=_mm512_loadu_ps(x+i),a=_mm512_sub_ps(v,_mm512_set1_ps(left?4.f:1.f));
  __m512 z=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(8192.f),_mm512_fmadd_ps(a,_mm512_set1_ps(256.f),_mm512_set1_ps(4096.f))));
  __m512i ix=_mm512_cvttps_epi32(z);
  __m512 l=_mm512_castsi512_ps(_mm512_i32gather_epi64(_mm512_castsi512_si256(ix),soft_table,4));
  __m512 r=_mm512_castsi512_ps(_mm512_i32gather_epi64(_mm512_extracti64x4_epi64(ix,1),soft_table,4));
  __m512 lo=_mm512_permutex2var_ps(l,even,r),hi=_mm512_permutex2var_ps(l,odd,r);
  __m512 s=_mm512_fmadd_ps(_mm512_sub_ps(z,_mm512_cvtepi32_ps(ix)),_mm512_sub_ps(hi,lo),lo);
  __m512 u=_mm512_mask_mov_ps(s,_mm512_cmp_ps_mask(a,_mm512_set1_ps(16.f),_CMP_GT_OQ),a);
  __m512 value=left?_mm512_sub_ps(_mm512_fnmadd_ps(_mm512_set1_ps(.08f),v,u),_mm512_set1_ps(.035f))
                    :_mm512_add_ps(u,_mm512_fnmadd_ps(_mm512_set1_ps(.08f),v,_mm512_set1_ps(-.313261687f)));
  _mm512_storeu_ps(d+i,value);
  if(track)peak=_mm512_max_ps(peak,_mm512_abs_ps(value));
 }
 return peak;
}
#endif
#ifndef _WIN32
#include "join.h"
#include "w4_x86.h"
// Greedily tile each group of columns, leaving at most three rows for a masked tail.
static inline void project_tile(Job *a,int col){
 Mat m=a->m;int k=m.k,n=m.n;
 _Alignas(64) signed char tile[32*1920];
 const signed char*w=(const signed char*)a->model+m.w+col*k;
 Job local;
 if(a->group){
  if(k>1920)fail("Unsupported W4 width");
  w4_decode512(a,col,tile);
  if(n-col>=32)w4_decode512(a,col+16,tile+16*k);
  local=*a;local.tile=tile;local.tile_col=col;a=&local;w=tile;
 }
 const int*sum=(const int*)wt(a,m.sum)+col;
 const float *s=wt(a,m.s)+col,*bias=wt(a,m.bias)+col;
 int i=0;
 #define TILE(r,c) for(;i+r<=a->rows;i+=r)namak_q##r##x##c(a->qx+i*k,w,k,n,sum,s,bias,a->scale+i,a->y+i*n+col,a->u)
 if(n-col>=32){TILE(12,32);TILE(8,32);TILE(4,32);}
 else {TILE(12,16);TILE(8,16);TILE(4,16);}
 #undef TILE
 if(i<a->rows){
  Job tail=*a;tail.rows-=i;tail.scale+=i;tail.qx+=i*k;tail.y+=i*n;
  q512(&tail,col/16,col/16+imin(2,(n-col)/16));
 }
}
static void qpacked(Job*a){
 for(int j=0;j<a->m.n;j+=32)project_tile(a,j);
}
#endif
static inline void namak_act(float *d,const float*x,int n,int left){
#ifndef _WIN32
 if(vnni==1&&n%16==0){activation16(d,x,n,left,0);return;}
#endif
 for(int i=0;i<n;i+=8){
  __m256 v=_mm256_loadu_ps(x+i),a=_mm256_sub_ps(v,_mm256_set1_ps(left?4.f:1.f));
  __m256 z=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(8192.f),_mm256_fmadd_ps(a,_mm256_set1_ps(256.f),_mm256_set1_ps(4096.f))));
  __m256i ix=_mm256_cvttps_epi32(z);
  __m256 l=_mm256_i32gather_ps(soft_table,ix,4),r=_mm256_i32gather_ps(soft_table+1,ix,4);
  __m256 s=_mm256_fmadd_ps(_mm256_sub_ps(z,_mm256_cvtepi32_ps(ix)),_mm256_sub_ps(r,l),l);
  __m256 u=_mm256_blendv_ps(s,a,_mm256_cmp_ps(a,_mm256_set1_ps(16.f),_CMP_GT_OQ));
  if(!left)_mm256_storeu_ps(d+i,_mm256_add_ps(u,_mm256_fnmadd_ps(_mm256_set1_ps(.08f),v,_mm256_set1_ps(-.313261687f))));
  else _mm256_storeu_ps(d+i,_mm256_sub_ps(_mm256_fnmadd_ps(_mm256_set1_ps(.08f),v,u),_mm256_set1_ps(left?.035f:.313261687f)));
 }
}
static inline void namak_conv(Job*a,int n,int c,int F,int Fin,int step){
 int T=a->rows/F;
 for(int row=0;row<T;row++)for(int f=0;f<F;f++){
  float*d=a->y+(row*F+f)*n;
  __m256 s[16];
  for(int j=0;j<n/8;j++)s[j]=_mm256_loadu_ps(a->r+j*8);
  for(int m=0;m<9;m++){
   int u=f*step+m%3-(step==1);if(u<0||u>=Fin)continue;
   const float*in=a->x+((row*(c==8?2:1)+m/3)*Fin+u)*c;
   for(int v=0;v<c;v++){
    __m256 b=_mm256_set1_ps(in[v]);const float*w=a->z+(m*c+v)*n;
    for(int j=0;j<n/8;j++)s[j]=_mm256_fmadd_ps(b,_mm256_loadu_ps(w+8*j),s[j]);
   }
  }
  for(int j=0;j<n/8;j++)_mm256_storeu_ps(d+8*j,s[j]);
 }
 namak_act(a->y,a->y,a->rows*n,0);
}
#include "convolution.h"

#ifndef _WIN32
NAMAK512 static void depthrange(Job *a,int l0,int r0){
 const int k=a->k,n=a->n;
 for(int i=l0;i<r0;i++){
  int first=i<k/2?k/2-i:0,last=imin(k,a->rows-i+k/2);
  for(int w=0;w<n;w+=64){
   __m512 a0=_mm512_loadu_ps(a->r+w),a1=_mm512_loadu_ps(a->r+w+16);
   __m512 a2=_mm512_loadu_ps(a->r+w+32),a3=_mm512_loadu_ps(a->r+w+48);
   for(int l=first;l<last;l++){
    const float *x=a->x+(i+l-k/2)*n+w,*v=a->z+l*n+w;
    a0=_mm512_fmadd_ps(_mm512_loadu_ps(x),_mm512_loadu_ps(v),a0);
    a1=_mm512_fmadd_ps(_mm512_loadu_ps(x+16),_mm512_loadu_ps(v+16),a1);
    a2=_mm512_fmadd_ps(_mm512_loadu_ps(x+32),_mm512_loadu_ps(v+32),a2);
    a3=_mm512_fmadd_ps(_mm512_loadu_ps(x+48),_mm512_loadu_ps(v+48),a3);
   }
   float*d=a->y+i*n+w;
   _mm512_storeu_ps(d,a0);_mm512_storeu_ps(d+16,a1);_mm512_storeu_ps(d+32,a2);_mm512_storeu_ps(d+48,a3);
  }
 }
 namak_act(a->y+l0*n,a->y+l0*n,n*(r0-l0),0);
}
#endif
static int fastop(Job*a){
 int r=a->rows,n=a->n,t=a->t;
 float*restrict y=a->y; const float *x=a->x,*z=a->z;
 switch(a->op){
#ifndef _WIN32
 case DW1:if(vnni!=1||a->n%64)return 0;depthrange(a,0,a->rows);break;
#endif
 case MIX:
#ifndef _WIN32
  if(vnni==1&&n==a->h*12){namak_mix12_z(x,z,y,t,n,a->h);break;}
  if(vnni==1&&a->h==1&&n%48==0){namak_wide_z(x,z,y,t,n);break;}
#endif
  if(n==a->h*12)namak_attention12(x,z,y,t,n,a->h);
  else if(a->h==1&&n%24==0)namak_mixwide(x,z,y,t,n);
  else return 0;
  break;
 case C2:
#ifndef _WIN32
  if(vnni==1&&a->u==3){conv128(a);break;}
  if(vnni==1&&a->u==2){conv32(a);break;}
#endif
  if(a->u==1)namak_conv(a,8,1,80,80,1);
  else if(a->u==2)namak_conv(a,32,8,39,80,2);
  else namak_conv(a,128,32,19,39,2);
  break;
 case ACT:namak_act(y,x,n*r,a->u);break;
 case BYPASS:for(int i=0;i<r;i++)for(int j=0;j<n;j++){int k=i*n+j;y[k]=x[k]+z[j]*(y[k]-x[k]);}break;
 case UP:for(int i=0;i<r;i++){
  const float *v=x+(i/a->k)*n;float *d=y+i*a->c;
  for(int j=0;j<n;j++)d[j]+=z[j]*(v[j]-d[j]);
 }break;
 case DOWN:if(a->k>=8)return 0;for(int i=0;i<r;i++){
  memset(y+i*n,0,n*4);
  for(int l=0;l<a->k;l++)namak_f32_axpy(y+i*n,x+imin(t-1,i*a->k+l)*a->c,z[l],n);
 } break;
 case ZHEAD:for(int i=0;i<r;i++)for(int j=0;j<n;j++)y[i*n+j]*=x[(i*3+2)*n+j];break;
 case TRANS:for(int i=0;i<r;i++)for(int f=0;f<19;f++)for(int j=0;j<128;j++)y[i*n+j*19+f]=x[i*n+128*f+j];break;
 default:return 0;
 }
 return 1;
}
// Mobile range on AVX2 is different. The full 127 zero point is for VNNI only.
#ifndef _WIN32
NAMAK512 static void quant_fast(Job *j){
 int k=j->m.k;
 for(int i=0;i<j->rows;i++){
  const float *x=j->x+(size_t)i*k;
  unsigned char *dst=j->qx+(size_t)i*k;
  __m512 a=_mm512_set1_ps(1.e-7f),b=a,c=a,d=a;
  __m512i mask=_mm512_set1_epi32(0x7fffffff);
  #define ABSV(l) _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_loadu_ps(x+l)),mask))
  int l=0;
  // Feed-forward and stem tiles retire this float row immediately.
  // Fold the reduction into activation while the values are in registers.
  if(j->v){a=activation16(j->x+(size_t)i*k,x,k,j->v==2,1);l=k;}
  for(;l+63<k;l+=64){
   a=_mm512_max_ps(a,ABSV(l));b=_mm512_max_ps(b,ABSV(l+16));
   c=_mm512_max_ps(c,ABSV(l+32));d=_mm512_max_ps(d,ABSV(l+48));
  }
  a=_mm512_max_ps(_mm512_max_ps(a,b),_mm512_max_ps(c,d));
  for(;l<k;l+=16)a=_mm512_max_ps(a,ABSV(l));
  #undef ABSV
  float peak=_mm512_reduce_max_ps(a);
  j->scale[i]=peak*(1.f/127);
  __m512 z=_mm512_set1_ps(127.f/peak);
  for(l=0;l<k;l+=16){
   __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(z,_mm512_loadu_ps(x+l)));
   _mm_storeu_si128((__m128i*)(dst+l),_mm512_cvtepi32_epi8(_mm512_add_epi32(q,_mm512_set1_epi32(127))));
  }
 }
}
#endif

NAMAK512 static void mixrange(const float *v,const float *p,float *y,int t,int n,int h,int l,int r){
 for(int m=0;m<h;m++){
  for(int i=l;i<r;i+=12){
   int count=r-i<12?r-i:12;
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
NAMAK512 static void wide_range(const float *v,const float *p,float *y,int t,int n,int l,int r){
 for(int i=l;i<r;i+=8){
  int count=r-i<8?r-i:8;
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

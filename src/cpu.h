// Per-vector activation quantization. On AVX2 the narrower unsigned range
// keeps the signed pairwise multiply-add within 16 bits.
static int vnni;
static inline float hsum(__m256 x){
 __m128 y=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 y=_mm_add_ps(y,_mm_movehl_ps(y,y));return _mm_cvtss_f32(_mm_add_ss(y,_mm_shuffle_ps(y,y,1)));
}
static inline float dot(const float *a,const float *b,int n){
 __m256 v=_mm256_setzero_ps();int i=0;
 for(;i+7<n;i+=8)v=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),v);
 float f=hsum(v);for(;i<n;i++)f+=a[i]*b[i];return f;
}
static void qrows(void *ctx,int l,int r){
 Job *a=ctx;int k=a->m.k,q=vnni?127:63;
 for(int i=l;i<r;i++){
  const float *v=a->x+i*k;float peak=1e-7f;
  for(int j=0;j<k;j++)peak=fmaxf(peak,fabsf(v[j]));
  float z=q/peak;a->scale[i]=peak/q;
  for(int j=0;j<k;j++)a->qx[i*k+j]=(unsigned char)((int)nearbyintf(v[j]*z)+q);
 }
}
#ifdef _WIN32
#define q512 q256
#include <cpuid.h>
#else
#ifndef __clang__
#define VNNI_ATTR __attribute__((target("avx512f,avx512bw,avx512vnni")))
#else
#define VNNI_ATTR __attribute__((target("avx512f,avx512bw,avx512vnni,evex512")))
#endif
VNNI_ATTR static void q512(void *ctx,int l,int r){
 const Job *a=ctx;Mat m=a->m;const int k=m.k,n=m.n;
 for(int i=l;i<r;i++){
  int row=i/(n/16)*8,col=i%(n/16)*16;
  const int *p=a->tile?(const int*)(a->tile+(col-a->tile_col)*k):(const int*)(a->model+m.w+col*k);
  __m512i corr=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(wt(a,m.sum)+col));
  __m512i v[8];for(int j=0;j<8;j++)v[j]=corr;
  int lim=imin(a->rows-row,8);
  for(int j=0;j<k/4;j++){
   __m512i w=_mm512_loadu_si512(p+16*j);
   for(int u=0;u<8;u++){
    int ix=row+((u<lim)?u:0);
    __m512i t=_mm512_set1_epi32(((int*)a->qx)[ix*(k/4)+j]);
    v[u]=_mm512_dpbusd_epi32(v[u],t,w);
   }
  }
  __m512 s=_mm512_loadu_ps(wt(a,m.s)+col),b=_mm512_loadu_ps(wt(a,m.bias)+col);
  for(int u=0;u<lim;u++){
   __m512 t=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v[u]),_mm512_mul_ps(s,_mm512_set1_ps(a->scale[row+u])),b);
   float *dst=a->y+(row+u)*n+col;
   _mm512_storeu_ps(dst,a->u?_mm512_add_ps(t,_mm512_loadu_ps(dst)):t);
  }
 }
}
#endif
static void q256(void *ctx,int l,int r){
 const Job *a=ctx;Mat m=a->m;int k=m.k,n=m.n;
 for(int i=l;i<r;i++){
  int row=i/(n/16)*4,col=i%(n/16)*16;
  const int *p=a->tile?(const int*)(a->tile+(col-a->tile_col)*k):(const int*)(a->model+m.w+col*k);
  __m256i v[4][2],one=_mm256_set1_epi16(1);
  for(int b=0;b<2;b++){
   __m256i corr=_mm256_mullo_epi32(_mm256_set1_epi32(-63),_mm256_loadu_si256((__m256i*)(wt(a,m.sum)+col+b*8)));
   for(int u=0;u<4;u++)v[u][b]=corr;
  }
  int lim=imin(a->rows-row,4);
  for(int j=0;j<k/4;j++){
   __m256i w0=_mm256_loadu_si256((__m256i*)(p+16*j)),w1=_mm256_loadu_si256((__m256i*)(p+16*j+8));
   for(int u=0;u<4;u++){
    int ix=row+((u<lim)?u:0);
    __m256i t=_mm256_set1_epi32(((int*)a->qx)[ix*(k/4)+j]);
    v[u][0]=_mm256_add_epi32(v[u][0],_mm256_madd_epi16(_mm256_maddubs_epi16(t,w0),one));
    v[u][1]=_mm256_add_epi32(v[u][1],_mm256_madd_epi16(_mm256_maddubs_epi16(t,w1),one));
   }
  }
  for(int b=0;b<2;b++){
   __m256 s=_mm256_loadu_ps(wt(a,m.s)+col+8*b),bias=_mm256_loadu_ps(wt(a,m.bias)+col+8*b);
   for(int u=0;u<lim;u++){
    __m256 t=_mm256_fmadd_ps(_mm256_cvtepi32_ps(v[u][b]),_mm256_mul_ps(s,_mm256_set1_ps(a->scale[row+u])),bias);
    float *dst=a->y+(row+u)*n+col+8*b;
    _mm256_storeu_ps(dst,a->u?_mm256_add_ps(t,_mm256_loadu_ps(dst)):t);
   }
  }
 }
}
__attribute__((target("avxvnni"))) static void qintel(void *ctx,int l,int r){
 const Job *a=ctx;Mat m=a->m;int k=m.k,n=m.n;
 for(int i=l;i<r;i++){
  int row=i/(n/16)*4,col=i%(n/16)*16;
  const int *p=a->tile?(const int*)(a->tile+(col-a->tile_col)*k):(const int*)(a->model+m.w+col*k);
  __m256i v[4][2];
  for(int b=0;b<2;b++){
   __m256i corr=_mm256_mullo_epi32(_mm256_set1_epi32(-127),_mm256_loadu_si256((__m256i*)(wt(a,m.sum)+col+b*8)));
   for(int u=0;u<4;u++)v[u][b]=corr;
  }
  int lim=imin(a->rows-row,4);
  for(int j=0;j<k/4;j++){
   __m256i w0=_mm256_loadu_si256((__m256i*)(p+16*j)),w1=_mm256_loadu_si256((__m256i*)(p+16*j+8));
   for(int u=0;u<4;u++){
    int ix=row+((u<lim)?u:0);
    __m256i t=_mm256_set1_epi32(((int*)a->qx)[ix*(k/4)+j]);
    v[u][0]=_mm256_dpbusd_avx_epi32(v[u][0],t,w0);
    v[u][1]=_mm256_dpbusd_avx_epi32(v[u][1],t,w1);
   }
  }
  for(int b=0;b<2;b++){
   __m256 s=_mm256_loadu_ps(wt(a,m.s)+col+8*b),bias=_mm256_loadu_ps(wt(a,m.bias)+col+8*b);
   for(int u=0;u<lim;u++){
    __m256 t=_mm256_fmadd_ps(_mm256_cvtepi32_ps(v[u][b]),_mm256_mul_ps(s,_mm256_set1_ps(a->scale[row+u])),bias);
    float *dst=a->y+(row+u)*n+col+8*b;
    _mm256_storeu_ps(dst,a->u?_mm256_add_ps(t,_mm256_loadu_ps(dst)):t);
   }
  }
 }
}
static void compute(void*ctx,int start,int end){
 const Job *a=ctx;const int n=a->n,c=a->c,t=a->t,h=a->h,k=a->k;
 float *restrict y=a->y;const float *restrict x=a->x,*z=a->z,*r=a->r;
 if(a->op==COPYROW){memcpy(y+start*n,x+start*n,(end-start)*n*4);return;}
 for(int i=start;i<end;i++){
  float *d=y+i*n;
  switch(a->op){
  case C2:{
   int F=a->u==1?80:(a->u==2?39:19),Fin=a->u==3?39:80;
   int T=a->rows/a->b/F,row=i/F,f=(i%F)*(a->u==1?1:2)-(a->u==1);
   int v=(row/T)*t+(row%T)*(a->u==2?2:1);
   __m256 b[16];int g=n/8;for(int j=0;j<g;j++)b[j]=_mm256_loadu_ps(r+j*8);
   for(int m=0;m<9;m++){
    int u=f+m%3;if(u<0||u>=Fin)continue;
    const float*in=x+((v+m/3)*Fin+u)*c;
    for(int p=0;p<c;p++){
     __m256 q=_mm256_set1_ps(in[p]);
     const float *w=z+(m*c+p)*n;
     for(int j=0;j<g;j++)b[j]=_mm256_fmadd_ps(q,_mm256_loadu_ps(w+j*8),b[j]);
    }
   }
   for(int j=0;j<g;j++)_mm256_storeu_ps(d+8*j,b[j]);
   for(int j=0;j<n;j++)d[j]=sw(d[j],0);
   break;}
  case DW1:case DW2:{
   memcpy(d,r,n*4);int f=i%19,l=a->op==DW1?i%t:i/19%t;
   for(int p=0;p<k;p++){
    int v=a->op==DW1?p-k/2:p/7-3,u=a->op==DW1?0:p%7-3;
    if(l+v<0||l+v>=t||f+u<0||f+u>=19)continue;
    const float*in=x+(i+(a->op==DW1?v:v*19+u))*n;
    const float*w=z+p*n;
    for(int j=0;j<n;j++)d[j]+=in[j]*w[j];
   }
   if(a->op==DW1)for(int j=0;j<n;j++)d[j]=sw(d[j],0);
   break;}
  case NORM:{float sum=0;for(int j=0;j<n;j++){float v=d[j]-z[j];sum+=v*v;}
   float s=expf(*r)/sqrtf(fmaxf(sum/n,1e-20f));for(int j=0;j<n;j++)d[j]*=s;break;}
  case POS:for(int j=0;j<n;j++)d[j]=dot(x+i*48,z+j*48,48);break;
  case SCORE:{
   int u=i%t,m=i/t%h,bat=i/(h*t);
   const float*q=x+(bat*t+u)*68*h+m*32,*p=x+(bat*t+u)*68*h+64*h+m*4;
   float peak=-1e30f;
   for(int j=0;j<t;j++){
    const float *v=z+((j-u+t-1)*h+m)*4;
    float b=dot(q,x+(bat*t+j)*68*h+(h+m)*32,32)+p[0]*v[0]+p[1]*v[1]+p[2]*v[2]+p[3]*v[3];
    d[j]=b;peak=fmaxf(peak,b);}
   float s=0;for(int j=0;j<t;j++){d[j]=expf(d[j]-peak);s+=d[j];}
   for(int j=0;j<t;j++)d[j]/=s;break;}
  case MIX:{
   int dim=n/h;memset(d,0,4*n);
   for(int p=0;p<h;p++){
    const float*w=z+((i/t*c+p)*t+i%t)*t;
    for(int j=0;j<t;j++){
     const float*v=x+(i/t*t+j)*n+p*dim;
     for(int l=0;l<dim;l++)d[p*dim+l]+=v[l]*w[j];
    }
   }break;}
  case ACT:for(int j=0;j<n;j++)d[j]=sw(x[i*n+j],a->u);break;
  case GATE:
   // Avoid overflow of expf and a non-finite fast reciprocal on very negative gates.
   // Below -86 the sigmoid is smaller than 4.5e-38. Clamp before exp, then mask.
   for(int j=0;j<n;j++){
    float g=x[i*n*2+n+j];
    float r=x[i*n*2+j]/(1.f+expf(-fmaxf(g,-86.f)));
    d[j]=g < -86.f ? 0.f : r;
   }break;
  case NONLIN:for(int j=0;j<n;j++)d[j]=tanhf(x[i*n*3+j])*x[i*n*3+n+j];break;
  default:for(int j=i*n;j<(i+1)*n;j++)element(a,j);
  }
 }
}

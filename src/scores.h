#ifndef _WIN32
// Preserve the original eight partial sums and positional FMA order.
// Pack the keys for one head, then compute 16 time positions per SIMD block.
__attribute__((noinline)) static void normalize_scores(float *d,int t,float peak){
 float sum=0;
 for(int j=0;j<t;j++){d[j]=expf(d[j]-peak);sum+=d[j];}
 for(int j=0;j<t;j++)d[j]/=sum;
}
NAMAK512 static void score_columns(Job *j,float *tmp,int lo,int hi){
 const int t=j->t,h=j->h,stride=(t+15)&~15;
 const float *r=j->z,*x=j->x;
 for(int head=lo;head<hi;head++){
  float *keys=tmp,*rel=tmp+stride*32;
  if(stride!=t){memset(keys+(stride-16)*32,0,512*sizeof(float));memset(rel,0,8*stride*sizeof(float));}
  for(int n=0;n<t;n++)for(int k=0;k<32;k++)
   keys[(n/16)*512+16*k+n%16]=x[n*h*68+32*(h+head)+k];
  for(int n=0;n<2*t-1;n++)for(int k=0;k<4;k++)
    rel[k*2*stride+n]=r[(n*h+head)*4+k];
  for(int i=0;i<t;i++){
   float *out=j->y+(head*t+i)*t;
   const float *q=x+i*h*68+32*head,*p=x+i*h*68+64*h+4*head;
   __m512 high=_mm512_set1_ps(-1e30f);
   for(int n=0;n<t;n+=16){
    const float *w=keys+n*32;
    __m512 v[8];
    for(int k=0;k<8;k++)v[k]=_mm512_setzero_ps();
    #pragma GCC unroll 4
    for(int k=0;k<32;k+=8){
     #pragma GCC unroll 8
     for(int l=0;l<8;l++)v[l]=_mm512_fmadd_ps(_mm512_set1_ps(q[k+l]),_mm512_loadu_ps(w+(k+l)*16),v[l]);
    }
    for(int b=4;b;b/=2)for(int l=0;l<b;l++)v[l]=_mm512_add_ps(v[l],v[l+b]);
    const float *b=rel+n+(t-1-i);
    __mmask16 mask=t-n>=16?65535:((1u<<(t-n))-1);
    __m512 s=_mm512_fmadd_ps(_mm512_set1_ps(p[0]),_mm512_loadu_ps(b),v[0]);
    __m512 z=_mm512_mul_ps(_mm512_set1_ps(p[2]),_mm512_loadu_ps(b+4*stride));
    s=_mm512_fmadd_ps(_mm512_set1_ps(p[3]),_mm512_loadu_ps(b+6*stride),s);
    z=_mm512_fmadd_ps(_mm512_set1_ps(p[1]),_mm512_loadu_ps(b+2*stride),z);
    s=_mm512_add_ps(s,z);
    high=_mm512_mask_max_ps(high,mask,high,s);
    _mm512_mask_storeu_ps(out+n,mask,s);
   }
   normalize_scores(out,t,_mm512_reduce_max_ps(high));
  }
 }
}
#endif

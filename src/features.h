// 25 ms Povey window, 10 ms shift, Kaldi-compatible 80 mel bins.
static float window[400],cs[256],sn[256],mel[80][256];
static int reverse[512],lo[80],hi[80];
static float mels(float f){return 1127.f*logf(1+f/700);}
static void fbank_init(void){
 for(int i=0;i<400;i++)window[i]=pow(0.5-0.5*cos(2*PI*i/399),.85);
 for(int i=0;i<256;i++){cs[i]=cos(2*PI*i/512);sn[i]=-sin(2*PI*i/512);}
 for(int i=0;i<512;i++){int j=i,r=0;for(int v=0;v<9;v++){r=r*2+(j&1);j>>=1;}reverse[i]=r;}
 float f=mels(20),step=(mels(7600)-f)/81.f;
 for(int i=0;i<80;i++){
  float a=f+step*i,b=f+step*(i+1),c=f+step*(i+2);
  lo[i]=256;
  for(int j=0;j<256;j++){
   float x=mels(j*31.25f);if(x<=a||x>=c)continue;
   mel[i][j]=x<=b?(x-a)/(b-a):(c-x)/(c-b);lo[i]=imin(lo[i],j);hi[i]=j+1;
  }
 }
}
typedef struct{const short *pcm;int n;float *f;} Feat;
static void extract_tail(void *ctx,int first,int end){
 Feat *a=ctx;int length=a->n<16000?16000:a->n;
 for(int row=first;row<end;row++){
  float u[400],r[512]={0},b[512]={0},avg=0;
  for(int i=0;i<400;i++){
   int p=row*160-120+i;if(p<0)p=-p-1;if(p>=length)p=2*length-1-p;
   float v=p<a->n?a->pcm[p]*(1.f/32768):0;u[i]=v;avg+=v;
  }
  avg/=400;
  for(int j=0;j<400;j++)r[reverse[j]]=(u[j]-avg-.97f*(u[j?j-1:0]-avg))*window[j];
  for(int s=1;s<512;s*=2){
   for(int i=0;i<512;i+=2*s)for(int j=i;j<i+s;j++){
    int p=(j-i)*(256/s);
    float re=r[j+s]*cs[p]-b[j+s]*sn[p],im=b[j+s]*cs[p]+r[j+s]*sn[p];
    r[j+s]=r[j]-re;r[j]+=re;b[j+s]=b[j]-im;b[j]+=im;
   }
  }
  for(int j=0;j<256;j++)r[j]=r[j]*r[j]+b[j]*b[j];
  for(int j=0;j<80;j++){
   float v=0;for(int k=lo[j];k<hi[j];k++)v+=r[k]*mel[j][k];
   a->f[row*80+j]=logf(fmaxf(v,1.1920928955078125e-7f));
  }
 }
}
#ifdef NAMAK_COMPAT
#define extract extract_tail
#else
// Vectorize across time. Each FFT lane uses one original frame and mel grid.
static void extract(void *ctx,int first,int end){
 Feat *a=ctx;
 if(a->n<16000){extract_tail(ctx,first,end);return;}
 if(!first&&end){extract_tail(ctx,0,1);first++;}
 const __m512i dt=_mm512_setr_epi32(0,160,320,480,640,800,960,1120,1280,1440,1600,1760,1920,2080,2240,2400);
 for(;first+16<=end&&(first+15)*160+281<=a->n;first+=16){
  const short *src=a->pcm+first*160-120;
  __m512 r[512],b[512]={0},u[400],avg=_mm512_setzero_ps();
  for(int i=0;i<400;i++){
   __m512i v=_mm512_i32gather_epi32(dt,src+i,2);
   v=_mm512_srai_epi32(_mm512_slli_epi32(v,16),16);
   u[i]=_mm512_mul_ps(_mm512_cvtepi32_ps(v),_mm512_set1_ps(1.f/32768));
   avg=_mm512_add_ps(avg,u[i]);
  }
  avg=_mm512_mul_ps(avg,_mm512_set1_ps(.0025f));
  __m512 prev=_mm512_sub_ps(u[0],avg);
  for(int i=0;i<400;i++){
   __m512 x=_mm512_sub_ps(u[i],avg);
   r[reverse[i]]=_mm512_mul_ps(_mm512_fnmadd_ps(_mm512_set1_ps(.97f),prev,x),_mm512_set1_ps(window[i]));prev=x;
  }
  for(int i=400;i<512;i++)r[reverse[i]]=_mm512_setzero_ps();
  for(int s=1;s<512;s*=2)for(int i=0;i<512;i+=s*2)for(int j=i;j<i+s;j++){
   int p=(j-i)*(256/s);
   __m512 c=_mm512_set1_ps(cs[p]),z=_mm512_set1_ps(sn[p]);
   __m512 re=_mm512_fmsub_ps(r[j+s],c,_mm512_mul_ps(b[j+s],z));
   __m512 im=_mm512_fmadd_ps(r[j+s],z,_mm512_mul_ps(b[j+s],c));
   r[j+s]=_mm512_sub_ps(r[j],re);r[j]=_mm512_add_ps(r[j],re);
   b[j+s]=_mm512_sub_ps(b[j],im);b[j]=_mm512_add_ps(b[j],im);
  }
  for(int i=0;i<256;i++)r[i]=_mm512_fmadd_ps(r[i],r[i],_mm512_mul_ps(b[i],b[i]));
  for(int j=0;j<80;j++){
   __m512 v=_mm512_setzero_ps();float tmp[16];
   for(int k=lo[j];k<hi[j];k++)v=_mm512_fmadd_ps(r[k],_mm512_set1_ps(mel[j][k]),v);
   _mm512_storeu_ps(tmp,_mm512_max_ps(v,_mm512_set1_ps(1.1920928955078125e-7f)));
   for(int lane=0;lane<16;lane++)tmp[lane]=logf(tmp[lane]);
   for(int lane=0;lane<16;lane++)a->f[(first+lane)*80+j]=tmp[lane];
  }
 }
 extract_tail(ctx,first,end);
}
#endif

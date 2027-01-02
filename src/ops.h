// Shared numerical definitions. A job uses row-major tensors and byte offsets
// into the immutable model. The CUDA driver passes this POD by value.
enum {C2, DW2, TRANS, NORM, ADD, ACT, SWAPDIM, DOWN, UP, COPYROW, POS, SCORE, SOFT, MIX, GATE, DW1, BYPASS, NONLIN, ZHEAD, REDUCE, LINEAR, QUANT};
typedef struct {int k,n,w,s,sum,bias;} Mat;
typedef struct {int op,rows,n,t,b,c,h,k,u,v;float *x,*y,*z,*r;unsigned char *model;Mat m;unsigned char *qx;float *scale;int group;const signed char *tile;int tile_col;} Job;
#ifdef __CUDACC__
#define HD __device__ __forceinline__
#else
#define HD static inline
#endif
#ifndef __CUDACC__
static float soft_table[8194];
static void init_lut(void){for(int i=0;i<8194;i++)soft_table[i]=log1p(exp(i*(1./256)-16));}
#endif
HD float sw(float x,int left){
 float a=x-(left?4.f:1.f);
#ifndef __CUDACC__
 float v=fminf(8192.f,fmaxf(0.f,a*256+4096));int idx=(int)v;
 float s=soft_table[idx]+(v-idx)*(soft_table[idx+1]-soft_table[idx]);
 return (a>16?a:s)-.08f*x-(left?.035f:.313261687f);
#else
 return (a>17.f?a:log1pf(expf(a)))-.08f*x-(left?.035f:.313261687f);
#endif
}
HD int imin(int a,int b){return a<b?a:b;}
HD float* wt(const Job *a,int o){return (float*)(a->model+o);}
HD void element(const Job *a,int i){
 int n=a->n,t=a->t,c=a->c,h=a->h,k=a->k,j=i%n,row=i/n;
 float *x=a->x,*y=a->y,*z=a->z,*r=a->r;
 switch(a->op){
 case C2:{
  int F=(a->u==1?80:(a->u==2?39:19)),Fin=a->u==1?80:(a->u==2?80:39);
  int outT=a->rows/a->b/F;
  int tr=row/F,xx=(row%F)*(a->u==1?1:2)-(a->u==1);
  int yy=tr/outT*t+tr%outT*(a->u==2?2:1);
  float val=r[j];
  for(int q=0;q<9;q++){
   int f=xx+q%3;if(f<0||f>=Fin)continue;
   int p=((yy+q/3)*Fin+f)*c;
   for(int d=0;d<c;d++)val+=x[p+d]*z[(q*c+d)*n+j];
  }y[i]=sw(val,0);break;}
 case DW2:{
  int f=row%19,l=row/19%t;float val=r[j];
  for(int q=0;q<49;q++){int a1=q/7-3,a2=q%7-3;
   if(l+a1>=0&&l+a1<t&&f+a2>=0&&f+a2<19)val+=x[i+(a1*19+a2)*128]*z[q*128+j];}
  y[i]=val;break;}
 case TRANS:y[i]=x[row*2432+(j%19)*128+j/19];break;
 case ADD:y[i]+=x[i];break;
 case ACT:y[i]=sw(x[i],a->u);break;
 case SWAPDIM:y[i]=(j<c?x[row*c+j]:0);break;
 case DOWN:{
  int t2=(t+k-1)/k,p=row/t2*t;float val=0;
  for(int m=0;m<k;m++)val+=z[m]*x[(p+imin(t-1,(row%t2)*k+m))*c+j];
  y[i]=val;break;}
 case UP:{
  int p=row/t*((t+k-1)/k)+row%t/k;
  float q=y[row*c+j];y[row*c+j]=q+z[j]*(x[p*n+j]-q);break;}
 case COPYROW:y[i]=x[i];break;
 case POS:{
  float val=0;for(int q=0;q<48;q++)val+=x[row*48+q]*z[j*48+q];y[i]=val;break;}
 case SCORE:{
  int l=row%t,m=row/t%h,batch=row/(h*t);
  if(r && j>=(int)r[batch]){y[i]=-1000.f;break;}
  float *q=x+(batch*t+l)*68*h+m*32, *key=x+(batch*t+j)*68*h+32*h+m*32;
  float *pp=x+(batch*t+l)*68*h+64*h+m*4,*rel=z+((j-l+t-1)*h+m)*4;
  float val=0;for(int v=0;v<32;v++)val+=q[v]*key[v];
  for(int v=0;v<4;v++)val+=pp[v]*rel[v];y[i]=val;break;}
 case MIX:{
  int m=j/(n/h),b=row/t;float *q=z+((b*c+m)*t+row%t)*t;
  float val=0;for(int u=0;u<t;u++)val+=q[u]*x[(b*t+u)*n+j];
  y[i]=val;break;}
 case GATE:y[i]=(r && row%t>=(int)r[row/t])?0.f:x[row*n*2+j]/(1.f+expf(-x[row*n*2+n+j]));break;
 case DW1:{
  int l=row%t;float val=r[j];for(int q=0;q<k;q++){
   int m=q-k/2;if(l+m>=0&&l+m<t)val+=x[i+m*n]*z[q*n+j];}
  y[i]=sw(val,0);break;}
 case BYPASS:y[i]=x[i]+(y[i]-x[i])*z[j];break;
 case NONLIN:y[i]=tanhf(x[row*n*3+j])*x[row*n*3+n+j];break;
 case ZHEAD:y[i]*=x[row*n*3+2*n+j];break;
 case REDUCE:{int tc=(t+1)/2,start=row/tc*t;
  int p=start+(row%tc)*2; y[i]=x[p*n+j]*z[0]+x[imin(p+1,start+t-1)*n+j]*z[1];break;}
 }
}

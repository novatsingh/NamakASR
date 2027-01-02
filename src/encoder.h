// Six temporal resolutions. All stages use the same compiled projection layout.
typedef struct {Mat in,out;} Pair;
typedef struct {Mat in,out;int dw,b;} Conv;
typedef struct {Mat qkp;int pos;Pair ff[3],na,att[2];Conv conv[2];int bias,scale,mid,bypass;} Layer;
typedef struct {int d,count,ds,h,k,down,comb;} Stage;
#include "weights.h"
static unsigned char *weights,*model;static LOCAL unsigned char *qx;
static LOCAL float *scale,*A,*B,*C,*D,*X,*Y,*orig,*Q,*sim,*pos,*pe;
static LOCAL int lanes;
#ifdef USE_CUDA
#include "cuda.h"
static float *limits, *active_limits;
#else
#define device_alloc(n) mem(n)
#endif
#define W(o) ((float*)(model+image_offset(o)))
#if !defined(USE_CUDA) && !defined(_WIN32)
#include "scores.h"
#endif
static void shared(Job a){
 if(a.op==SCORE&&a.t>=32){
  #pragma omp parallel for
  for(int h=0;h<a.h;h++){
   float buf[40*912];score_columns(&a,buf,h,h+1);
  }return;
 }
 if(a.op==LINEAR){
  int k=a.m.k,n=a.m.n;
  #pragma omp parallel
  {
   int id=omp_get_thread_num(),num=omp_get_num_threads();
   int l=a.rows*id/num,r=a.rows*(id+1)/num;
   Job j=a;j.rows=r-l;j.x+=l*k;j.qx+=l*k;j.scale+=l;quant_fast(&j);
   #pragma omp barrier
   int cnt=(n+31)/32;
   for(int ix=cnt*id/num;ix<cnt*(id+1)/num;ix++){
    project_tile(&a,ix*32);
   }
  }return;
 }
 if(a.op==C2){
  #pragma omp parallel
  {
   int id=omp_get_thread_num(),num=omp_get_num_threads();
   int f=a.u==1?80:a.u==2?39:19;
   int stride=a.u==1?80:a.u==2?1280:1248;
   int l=a.rows/f*id/num,r=a.rows/f*(id+1)/num;
   Job j=a;j.rows=(r-l)*f;j.x+=l*stride;j.y+=l*f*a.n;
   if(r>l)fastop(&j);
  }return;
 }
 if(a.op==MIX||a.op==DW1||a.op==NONLIN||a.op==GATE||a.op==ACT||a.op==NORM||a.op==POS){
  #pragma omp parallel
  {
   int id=omp_get_thread_num(),num=omp_get_num_threads();
   int l=a.rows*id/num,r=a.rows*(id+1)/num;
   if(a.op==ACT)namak_act(a.y+l*a.n,a.x+l*a.n,(r-l)*a.n,a.u);
   else if(a.op==DW1)depthrange(&a,l,r);
   else if(a.op==MIX&&a.h==1&&a.n%48==0)wide_range(a.x,a.z,a.y,a.t,a.n,l,r);
   else if(a.op==MIX&&a.n==a.h*12)mixrange(a.x,a.z,a.y,a.t,a.n,a.h,l,r);
   else compute(&a,l,r);
  }return;
 }
 if(!fastop(&a))compute(&a,0,a.rows);
}
static void run(Job a){
 a.model=model;
 if(a.op==LINEAR)w4_resolve(&a);
 if(intra&&vnni==1&&(a.op==LINEAR||a.op==C2||a.op==MIX||a.op==SCORE||a.rows*a.n>=20000)){shared(a);return;}
#ifdef USE_CUDA
 if(a.op==SCORE || a.op==GATE)a.r=active_limits;
 launch(&a);
#else
#ifndef _WIN32
 if(a.op==SCORE&&vnni==1&&a.t>=32){score_columns(&a,B,0,a.h);return;}
#endif
 if(a.op==LINEAR){
  int tile=vnni==1?8:4;
#ifndef _WIN32
  if(vnni==1&&!(a.m.k%16))quant_fast(&a);else
#endif
  team(qrows,&a,a.rows,a.rows*a.m.k>35000);
#ifndef _WIN32
  if(vnni==1){qpacked(&a);return;}
#endif
  if(a.group){w4_avx2(&a);return;}
  team(vnni==1?q512:(vnni==2?qintel:q256),&a,(a.rows+tile-1)/tile*(a.m.n/16),(long long)a.rows*a.m.n*a.m.k>450000);
 }else if(!fastop(&a))team(compute,&a,a.rows,a.rows*a.n>=18000||a.op==MIX||a.op==C2||a.op==DW2);
#endif
}
static void linear(Mat m,float *in,float *out,int rows,int add){
 Job j={.op=LINEAR,.m=m,.x=in,.y=out,.rows=rows,.n=m.n,.u=add,.qx=qx,.scale=scale};run(j);
}
static void op(int kind,int rows,int n,float *in,float *out,float *z,float *r,int t,int c,int h,int k,int u){
 Job a={.op=kind,.rows=rows,.n=n,.x=in,.y=out,.z=z,.r=r,.t=t,.b=lanes,.c=c,.h=h,.k=k,.u=u};run(a);
}
#ifndef USE_CUDA
static void activated_projection(Mat m,float *x,float *out,int rows,int add,int left){
 #ifdef NAMAK_FAST23
 if(vnni==1 && m.k%16==0){
  Job j={.op=LINEAR,.m=m,.x=x,.y=out,.rows=rows,.n=m.n,.u=add,.v=1+left,.qx=qx,.scale=scale};
  run(j);
  return;
 }
 #endif
 op(ACT,rows,m.k,x,x,0,0,0,0,0,0,left);
 linear(m,x,out,rows,add);
}
#include "compact.h"
#endif
static void arena_init(void);
static void init_encoder(void){
#ifdef USE_CUDA
 gpu_init();limits=device_alloc(6*MAX_BATCH*sizeof(float));model=device_alloc(model_bytes);to_device(model,weights,model_bytes);
#else
 model=weights;
 #if defined(__GNUC__) && !defined(_WIN32)
 #ifdef NAMAK_COMPAT
 vnni=0;
 #else
 __builtin_cpu_init();vnni=__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512bw")&&!getenv("NAMAKSSR_AVX2");
 if(!vnni && !getenv("NAMAKSSR_AVX2") && __builtin_cpu_supports("avxvnni"))vnni=2;
 #endif
 #elif defined(_WIN32)
 unsigned ax,bx,cx,dx;
 if(!getenv("NAMAKSSR_AVX2") && __get_cpuid_count(7,1,&ax,&bx,&cx,&dx) && (ax&16))vnni=2;
 #endif
 fprintf(stderr,"CPU %s, %d thread(s) per lane\n",vnni==1?"AVX512-VNNI":(vnni==2?"AVX-VNNI":"AVX2"),members);
#endif
 arena_init();
}

static void arena_init(void){
#ifndef USE_CUDA
 scratch=_mm_malloc(NAMAK_ARENA*sizeof(float),64);if(!scratch)fail("Cannot allocate aligned workspace");
 pe=common_pe;
 if(common_pe[47]!=0)return;
#else
 const int L=MAX_T*MAX_BATCH;
 A=device_alloc((size_t)L*2432*4);B=device_alloc((size_t)L*2432*4);
 C=device_alloc((size_t)L*512*4);D=device_alloc((size_t)L*512*4);
 X=device_alloc((size_t)L*512*4);Y=device_alloc((size_t)L*512*4);
 orig=device_alloc((size_t)L*512*4);Q=device_alloc((size_t)L*544*4);
 sim=device_alloc((size_t)MAX_T*L*4*4);
 pos=device_alloc(2*MAX_T*32*4);pe=device_alloc(2*MAX_T*48*4);
 qx=device_alloc(L*2432);scale=device_alloc(L*4);
#endif
 float *a=mem(2*MAX_T*48*4);
 for(int i=1-MAX_T;i<MAX_T;i++){
  double v=sqrt(48.)*log1p(fabs((double)i)/sqrt(48.));
  double ang=atan(v*(2*PI/48.))*(i<0?-1:1);
  float *p=a+(MAX_T-1+i)*48;
  for(int f=0;f<24;f++){p[2*f]=cos(ang*(1+f));p[2*f+1]=sin(ang*(1+f));}p[47]=1;
 }
#ifdef USE_CUDA
 to_device(pe,a,(2*MAX_T-1)*48*4);
#else
 memcpy(pe,a,(2*MAX_T-1)*48*4);
#endif
 free(a);
}
#ifdef USE_CUDA
static void linear_act(Mat m,float *in,float *out,int rows){
 Job j={.op=LINEAR,.m=m,.x=in,.y=out,.rows=rows,.n=m.n,.v=1,.qx=qx,.scale=scale};run(j);
}
#endif
static void ff(Pair p,int rows){
#ifdef USE_CUDA
 linear_act(p.in,Y,B,rows);
 linear(p.out,B,Y,rows,1);
#else
 for(int off=0;off<rows;off+=96){
  int size=imin(rows-off,96);
  linear(p.in,Y+off*p.in.k,A,size,0);
  activated_projection(p.out,A,Y+off*p.out.n,size,1,1);
 }
#endif
}
static void block(const Layer *l,Stage s,int t){
 int rows=t*lanes,d=s.d,h=s.h;
 op(COPYROW,rows,d,Y,orig,0,0,0,0,0,0,0);
 linear(l->qkp,Y,Q,rows,0);
 op(POS,2*t-1,4*h,pe+(MAX_T-t)*48,pos,W(l->pos),0,0,0,0,0,0);
 op(SCORE,rows*h,t,Q,sim,pos,0,t,0,h,0,0);
 ff(l->ff[0],rows);
 int width=l->na.out.k;
 linear(l->na.in,Y,A,rows,0);
 op(NONLIN,rows,width,A,B,0,0,0,0,0,0,0);
 op(MIX,rows,width,B,C,sim,0,t,h,1,0,0);
 op(ZHEAD,rows,width,A,C,0,0,0,0,0,0,0);
 linear(l->na.out,C,Y,rows,1);
 for(int it=0;it<2;it++){
  Pair a=l->att[it];Conv v=l->conv[it];
  linear(a.in,Y,A,rows,0);
  op(MIX,rows,a.in.n,A,B,sim,0,t,h,h,0,0);
  linear(a.out,B,Y,rows,1);
  linear(v.in,Y,A,rows,0);
  op(GATE,rows,d,A,B,0,0,t,0,0,0,0);
  op(DW1,rows,d,B,A,W(v.dw),W(v.b),t,0,0,s.k,0);
  linear(v.out,A,Y,rows,1);
  ff(l->ff[it+1],rows);
  if(it==0)op(BYPASS,rows,d,orig,Y,W(l->mid),0,0,0,0,0,0);
 }
 op(NORM,rows,d,0,Y,W(l->bias),W(l->scale),0,0,0,0,0);
 op(BYPASS,rows,d,orig,Y,W(l->bypass),0,0,0,0,0,0);
}
static int encode(float *features,int frames,int batch,float*dst){
 int t=(frames-7)/2,L=t*batch;
 if(frames<100||frames>3000||t>MAX_T||batch<1||batch>MAX_BATCH)fail("Bad batch shape");
 lanes=batch;
#ifdef USE_CUDA
 to_device(D,features,frames*batch*80*4);

 op(C2,(frames-2)*80*batch,8,D,A,W(conv0[0]),W(conv0[1]),frames,1,0,0,1);
 op(C2,(t+2)*39*batch,32,A,B,W(conv4[0]),W(conv4[1]),frames-2,8,0,0,2);
 op(C2,L*19,128,B,A,W(conv7[0]),W(conv7[1]),t+2,32,0,0,3);
 op(DW2,L*19,128,A,B,W(stem_dw[0]),W(stem_dw[1]),t,0,0,49,0);
 for(int i=0;i<L*19;i+=MAX_T*batch){
  int n=imin(L*19-i,MAX_T*batch);
  linear_act(stem1,B+i*128,D,n);
  linear(stem2,D,A+i*128,n,1);
 }
 op(TRANS,L,2432,A,B,0,0,0,0,0,0,0);
 linear(stem3,B,Y,L,0);
#else
 if(batch!=1||t>896)fail("Bad CPU chunk length");
 stem_tiled(features,t);
#endif
 op(NORM,L,192,0,Y,W(stem_norm[0]),W(stem_norm[1]),0,0,0,0,0);
 int prev=192,idx=0;
 for(int i=0;i<6;i++){
  Stage s=stages[i];int dt=(t+s.ds-1)/s.ds;
#ifdef USE_CUDA
  active_limits=limits+i*MAX_BATCH;
#else
  // Widen in descending order so no source row is overwritten.
  if(i==1)for(int row=L-1;row>=0;--row){
   if(row)memmove(scratch+row*512,Y+row*prev,prev*sizeof(float));
   memset(scratch+row*512+prev,0,(512-prev)*sizeof(float));
  }
  layout(i,t,s);
#endif
#ifdef USE_CUDA
  if(i==1)op(SWAPDIM,L,512,Y,X,0,0,t,prev,0,0,0);
#endif
  if(i){
   op(DOWN,dt*batch,s.d,X,Y,W(s.down),0,t,512,0,s.ds,0);
  }
  for(int l=0;l<s.count;l++)block(layers+idx++,s,dt);
  if(i)op(UP,L,s.d,Y,X,W(s.comb),0,t,512,0,s.ds,0);
 }
 int n=(t+1)/2;
#ifndef USE_CUDA
 Y=X+t*512;A=Y+n*512;qx=(unsigned char*)(A+n*512);scale=(float*)(qx+n*512);
#endif
 op(REDUCE,n*batch,512,X,Y,W(finish),0,t,0,0,0,0);
 linear(encout,Y,A,n*batch,0);
#ifdef USE_CUDA
 from_device(dst,A,n*batch*512*4);
#else
 memcpy(dst,A,n*batch*512*4);
#endif
 return n;
}

#ifndef USE_CUDA
static void arena_free(void){_mm_free(scratch);scratch=NULL;}
#endif

// Scratch is in floats. The stem and each successive encoder stage have
// different lifetimes. Keep persistent state at the low end of the arena.
// Max 18 seconds -> 1800 frames -> at most 896 encoded time rows.
enum {NAMAK_ARENA=4650000, NAMAK_STRIPE=48};
static LOCAL float *scratch;
static float common_pe[2*MAX_T*48];
static float *take(int *cursor,int count){
 int a=*cursor;*cursor+=(count+15)&~15;
 if(*cursor>NAMAK_ARENA)fail("NAMAK scratch capacity exceeded");
 return scratch+a;
}
// X survives the stage transitions, while stage zero has no X yet.
// A,B,C and the query projection share a base. Score data must survive
// both value mixes. Quantization uses only the width of one projection.
static void layout(int i,int t,Stage s){
 int dt=(t+s.ds-1)/s.ds,cur=0;
 if(i) X=take(&cur,t*512);
 Y=take(&cur,dt*s.d);orig=take(&cur,dt*s.d);
 scale=take(&cur,dt);
 pos=take(&cur,(2*dt-1)*4*s.h);
 int width=(s.d*3)/4;
 int need=dt*width*5;
 int ff=imin(dt,96)*s.d*4;
 if(ff>need)need=ff;
 A=Q=take(&cur,need);
 B=A+dt*width*3;C=B+dt*width;
 qx=(unsigned char*)take(&cur,((dt*2>imin(dt,96)*4?dt*2:imin(dt,96)*4)*s.d+3)/4);
 sim=take(&cur,dt*dt*s.h);
}
static void stem_tiled(float *f,int t){
 const int b=NAMAK_STRIPE;
 int cur=0;
 Y=take(&cur,t*192);
 float *input=take(&cur,2*MAX_T*80);
 memmove(input,f,(2*t+7)*80*4);
 int ext=b+6;
 float *u=take(&cur,(2*ext+5)*80*8),*v=take(&cur,(ext+2)*39*32);
 float *a=take(&cur,ext*2432),*dw=take(&cur,ext*2432);
 float *mid=take(&cur,b*19*384);
 qx=(unsigned char*)take(&cur,b*19*96);
 scale=take(&cur,b*19);
 for(int base=0;base<t;base+=b){
  int size=imin(t-base,b),first=base>3?base-3:0;
  int count=imin(t,base+size+3)-first,start=(base-first)*19;
  op(C2,(2*count+5)*80,8,input+first*160,u,W(conv0[0]),W(conv0[1]),2*count+7,1,0,0,1);
  op(C2,(count+2)*39,32,u,v,W(conv4[0]),W(conv4[1]),2*count+5,8,0,0,2);
  op(C2,count*19,128,v,a,W(conv7[0]),W(conv7[1]),count+2,32,0,0,3);
  Job j={.op=DW2,.rows=count*19,.n=128,.x=a,.y=dw,.z=W(stem_dw[0]),.r=W(stem_dw[1]),.t=count,.k=49,.b=1};
#ifndef _WIN32
  if(vnni==1){
   if(intra){
    #pragma omp parallel
    {int id=omp_get_thread_num(),num=omp_get_num_threads();namak_dw2(&j,start+size*19*id/num,start+size*19*(id+1)/num);}
   }else namak_dw2(&j,start,start+size*19);
  }else
#endif
  compute(&j,start,start+size*19);
  float *res=a+start*128;
  linear(stem1,dw+start*128,mid,size*19,0);
  op(ACT,size*19,384,mid,mid,0,0,0,0,0,0,1);
  linear(stem2,mid,res,size*19,1);
  op(TRANS,size,2432,res,dw,0,0,0,0,0,0,0);
  linear(stem3,dw,Y+base*192,size,0);
 }
}

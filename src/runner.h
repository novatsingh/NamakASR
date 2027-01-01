// NamakASR 2.3 Linux scheduler. A single request owns the queue.
// Encoder scratch is private. The same checkpoint is mapped once.
#include <stdatomic.h>
extern int namakasr_plan(int n,int original),namakasr_cut(int left,int future,int quiet);
static int workers;
typedef struct{int off,n,id;} Part;
static Part *jobs;
static int count_jobs,complete,epoch;
static _Atomic int cursor;
static const short *samples;
static char **sentences;

static int encode_only(const short *p,int n){
 int steps=nframes(n);Feat f={p,n,features};
 if(intra){
 #pragma omp parallel
 {int id=omp_get_thread_num(),num=omp_get_num_threads();int tiles=(steps-1)/16;extract(&f,id?1+16*(tiles*id/num):0,id+1==num?steps:1+16*(tiles*(id+1)/num));}
 }else extract(&f,0,steps);
 return encode(features,steps,1,encoded);
}
static void dispatch(void){
 for(;;){
  int i=atomic_fetch_add_explicit(&cursor,1,memory_order_relaxed);if(i>=count_jobs)break;
  Part a=jobs[i];const short *p=samples+a.off;
  int z=1;while(z<a.n&&p[z]==p[0])z++;
  if(z==a.n)continue;
  char text[CHARS];int t=encode_only(p,a.n);
  decode(encoded,t,text);sentences[a.id]=strdup(text);
  if(!sentences[a.id])fail("Output memory");
 }
}
static void *lane23(void *unused){
 arena_init();features=scratch+180000;encoded=scratch;
 int previous=0;LOCK;
 for(;;){
  while(previous==epoch)WAIT(go);
  previous=epoch;UNLOCK;
  dispatch();
  LOCK;if(++complete==workers-1)SIGNAL(done);
 }
 return NULL;
}
static void start_lane_pool(void){
 const char *v=getenv("NAMAK_THREADS");workers=v?atoi(v):9;if(workers<1||workers>16)fail("Use 1 to 16 lanes");
}
static void submit(const short *p,Part *parts,int size){
 static int started=0;
 if(!started){
  started=1;
  for(int i=1;i<workers;i++){
   pthread_t tid;
   if(pthread_create(&tid,0,lane23,NULL)){workers=i;break;}
   pthread_detach(tid);
  }
 }
 LOCK;cursor=0;jobs=parts;count_jobs=size;samples=p;complete=0;epoch++;
 SIGNAL(go);UNLOCK;dispatch();
 LOCK;while(complete<workers-1)WAIT(done);UNLOCK;
}
static int quick(const short *p,int n,char *text){
 intra=workers>1;omp_set_num_threads(imin(workers,6));
 int f=encode_only(p,n);intra=0;
 decode(encoded,f,text);return f;
}
static int longer(const void *a,const void *b){
 const Part *x=a,*y=b;return y->n-x->n;
}
static int boundary(const short*p,int n,int target){
 int radius=imin(target/4,2*16000),best=target;double value=1e100;
 for(int i=target-radius;i<=target+radius&&i+1920<n;i+=160){
  double a=0,b=0;
  for(int j=-1920;j<1920;j+=8){
   float x=p[i+j];a+=x*x;if(abs(j)<640)b+=x*x;
  }
  double d=(double)(i-target)/radius,z=(a+b*3+64000)*(1+2*d*d);
  if(z<value){value=z;best=i;}
 }
 return best;
}
// Estimate relative silence per local window. Retain both edges of each pause.
static int condense(short *p,int n,int relative){
 int frames=n/160;
 float *e=mem(frames*sizeof(float));
 for(int i=0;i<frames;i++){
  float v=0;for(int j=0;j<160;j++){float a=p[i*160+j];v+=a*a;}
  e[i]=v;
 }
 for(int i=0;i<frames;i+=400){
  float peak=0;
  for(int j=i;j<imin(frames,i+400);j++)peak=fmaxf(peak,e[j]);
  for(int j=i;j<imin(frames,i+400);j++)if(e[j]<peak*relative*relative*1e-6f)e[j]=0;
 }
 int out=0,start=0;
 for(int i=0;i<frames;){
  if(e[i]){i++;continue;}
  int lo=i;while(i<frames&&!e[i])i++;
  if(i-lo>24){
   int size=(lo+12)*160-start;
   memmove(p+out,p+start,size*2);out+=size;start=(i-12)*160;
  }
 }
 free(e);memmove(p+out,p+start,(n-start)*2);return out+n-start;
}
static char *many(short *pcm,int n){
 int original=n;
 short *raw=pcm;
 if(!raw){
  raw=mem(n*sizeof(short));
  for(int i=0;i<n;i+=240000)window_pcm(index16,i,imin(n-i,240000),raw+i);
 }
 if(n>288000&&!getenv("NAMAKSSR_KEEP_PAUSES")){
  int before=n;n=condense(raw,n,24);
  fprintf(stderr,"Kept %.3f of %.3f seconds after pause shortening.\n",n/16000.,before/16000.);
 }
 if(n<=288000){
  char*text=mem(CHARS);int i=1;while(i<n&&raw[i]==raw[0])i++;
  if(i<n)quick(raw,n,text);
  if(!pcm)free(raw);return text;
 }
 int m=namakasr_plan(n,original);
 int capacity=n/64000+2;
 Part *parts=mem(sizeof(Part)*capacity);sentences=mem(capacity*sizeof(char*));
 int off=0,i=0;
 while(off<n){
  int left=n-off,l;
  {
   int remain=m-i-1;
   if(remain<0)fail("Segment count");
   l=remain?boundary(raw+off,left,left/(remain+1)):left;
   l=namakasr_cut(left,remain,l);
  }
  if(l<=0||l>288000||i>=capacity)fail("Invalid segment length");
  parts[i]=(Part){off,l,i};off+=l;i++;
 }
 m=i;
 if(off!=n)fail("Incomplete segmentation");
 qsort(parts,m,sizeof(Part),longer);submit(raw,parts,m);
 if(!pcm)free(raw);free(parts);
 size_t size=1;for(int i=0;i<m;i++)if(sentences[i])size+=strlen(sentences[i])+1;
 char *all=mem(size);size_t used=0;
 for(int i=0;i<m;i++){
  char*s=sentences[i];uint32_t l=s?strlen(s):0;
  if(l){if(used)all[used++]='\n';memcpy(all+used,s,l);used+=l;}
  free(s);
 }
 free(sentences);

 return all;
}

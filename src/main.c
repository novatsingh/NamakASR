// Offline fixed-shape SpeedASR transducer runtime.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#ifdef BUNDLED
 #ifdef USE_CUDA
 #define ENTRY gpu_main
 #else
 #define ENTRY cpu_main
 #endif
 unsigned char *get_resource(unsigned id, DWORD *sz);
 void app_failure(const char *);
 void app_result(const char *,double,double,double,int);
 void app_progress(int,int);
#else
#define ENTRY wmain
#endif
#define MATCH(v,x) !wcscmp((v),L##x)
#define OPENPATH(v) _wfopen((v),L"rb")
typedef wchar_t PathChar;
#define NAMAK_WIDE_PATH
static double now(void){LARGE_INTEGER c,f;QueryPerformanceCounter(&c);QueryPerformanceFrequency(&f);return (double)c.QuadPart/f.QuadPart;}
#else
#define ENTRY main
#define MATCH(v,x) !strcmp(v,x)
#define OPENPATH(v) fopen((v),"rb")
typedef char PathChar;
static double now(void){struct timespec x;clock_gettime(CLOCK_MONOTONIC,&x);return x.tv_sec+x.tv_nsec*1e-9;}
#endif
#define PI 3.14159265358979323846
#define MAX_T 1500
#ifdef USE_CUDA
#define MAX_BATCH 6
#define BACKEND "CUDA SM89"
#else
#define MAX_BATCH 1
#define BACKEND "CPU x64"
#endif
#define MAXS 57600000
typedef uint64_t U;
static void fail(const char *s){fprintf(stderr,"NamakASR: %s\n",s);
#ifdef BUNDLED
 app_failure(s);
#endif
 exit(2);}
static void*mem(size_t sz){void *v=calloc(sz,1);if(!v)fail("Out of memory");return v;}
#ifdef USE_CUDA
#define LOCAL
#else
#define LOCAL _Thread_local
static void start_lane_pool(void);
#endif
#include <omp.h>
static LOCAL int intra;
#include "pool.h"
#include "ops.h"
#include "w4.h"
#include "cpu.h"
#ifndef USE_CUDA
#include "fused.h"
#endif
#include "features.h"
#include "encoder.h"
#include "decoder.h"
#include "input.h"
static LOCAL float *features,*encoded;
#include <sys/mman.h>
#include <sys/stat.h>
extern uint32_t libdeflate_crc32(uint32_t,const void*,size_t);
#include "model_image.h"
static void init(FILE *f){
 if(!f)fail("Cannot open checkpoint");
 struct stat st;
 if(fstat(fileno(f),&st))fail("Cannot stat checkpoint");
 uint32_t crc=expected_crc;
 size_t map_bytes=model_bytes;
 if(st.st_size==model_bytes || st.st_size==W4_BYTES){
  map_bytes=st.st_size;
  if(map_bytes==W4_BYTES){crc=W4_CRC;w4_init();}
  weights=mmap(NULL,map_bytes,PROT_READ,MAP_PRIVATE,fileno(f),0);
  if(weights==MAP_FAILED){fclose(f);fail("Cannot map checkpoint");}
 }else if(st.st_size>16&&st.st_size<40000000){
  weights=mmap(NULL,model_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(weights==MAP_FAILED||!expand_image(f,weights,&crc)){fclose(f);fail("Invalid compact checkpoint");}
  if(mprotect(weights,model_bytes,PROT_READ)){fclose(f);fail("Cannot protect checkpoint");}
 }else{fclose(f);fail("Invalid checkpoint length");}
 fclose(f);
 if(libdeflate_crc32(0,weights,map_bytes)!=crc)fail("Bad checkpoint");
 pack_joiner();
 init_lut();
#ifdef USE_CUDA
 pool_init();
#else
 start_lane_pool();
#endif
 fbank_init();init_encoder();
 #ifdef USE_CUDA
 features=mem(MAX_BATCH*3000*80*4);encoded=mem(MAX_BATCH*750*512*4);
#else
 features=scratch+180000;encoded=scratch;
#endif
}
static int nframes(int n){return n<16000?100:(n+80)/160;}
#define CHARS (MAX_STEPS*64+2)
#include "runner.h"
#include "batch.h"
#define transcribe many
#ifndef USE_CUDA
// Private stream for the local pad, one bounded segment per request.
// A second search can reuse the previous encoder output. No audio is re-encoded.
static void adaptive(void){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
 fwrite("NA20",1,4,stdout);fflush(stdout);
 int frames=0;
 for(;;){
  uint32_t n;size_t got=fread(&n,1,4,stdin);
  if(!got&&feof(stdin))break;
  if(got!=4||n>288000)fail("Bad segment length");
  char *text=mem(CHARS);
  if(!n){
   if(!frames)fail("No segment ready for second pass");
   search(encoded,frames,text,8);frames=0;
  }else{
   short *p=mem(2*n);
   if(fread(p,2,n,stdin)!=n)fail("Truncated segment");
   int j=1;while(j<(int)n&&p[j]==p[0])j++;
   path_cost=0;token_count=0;frames=0;
   if(j<(int)n){
    const short *wave=p;int len=(int)n;
    frames=quick(wave,len,text);
   }
   free(p);
  }
  uint32_t size=(uint32_t)strlen(text),tokens=token_count;
  fwrite(&size,4,1,stdout);fwrite(&path_cost,4,1,stdout);fwrite(&tokens,4,1,stdout);
  fwrite(text,1,size,stdout);fflush(stdout);free(text);
 }
}
#endif
static void serve(void){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
 fwrite("SA15",1,4,stdout);fflush(stdout);
 uint32_t k,n;
 for(;;){
  size_t got=fread(&k,1,4,stdin);
  if(!got&&feof(stdin))break;
  if(got!=4)fail("Truncated batch header");
  if(k==0||k>64)fail("Invalid batch count");
  while(k--){
   if(!fread(&n,4,1,stdin)||!n||n>MAXS)fail("Invalid sample count");
   short*p=mem(2*n);if(fread(p,2,n,stdin)!=n)fail("Truncated audio");
   char *s=transcribe(p,n);uint32_t size=(uint32_t)strlen(s);
   fwrite(&size,4,1,stdout);fwrite(s,1,size,stdout);fflush(stdout);
   free(p);free(s);
  }
 }
}
int ENTRY(int argc,PathChar **argv){
 if(argc==2&&MATCH(argv[1],"--version")){puts("NamakASR 2.6.0 | Namak 0.41.0 | " BACKEND " | SpeedASR 65M W4A8 / Q8");return 0;}
 if(argc!=3&&argc!=4)fail("Usage: ENGINE MODEL [--greedy] FILE.wav or FILE.mp3");
 if(argc==4){if(!MATCH(argv[2],"--greedy"))fail("Unknown option");beam_size=1;}
 double cold=now();
#ifdef BUNDLED
 init(NULL);
#else
 init(OPENPATH(argv[1]));
#endif
#ifndef USE_CUDA
 if(argc==3&&MATCH(argv[2],"--batch")){batch();return 0;}
 if(argc==3&&MATCH(argv[2],"--adaptive")){adaptive();return 0;}
#endif
 if(MATCH(argv[argc-1],"--worker")){serve();return 0;}
 int n;double start=now();short*pcm=read_audio(argv[argc-1],&n);
 double parsed=now();char *s=transcribe(pcm,n);
#ifdef BUNDLED
 app_result(s,n/16000.,now()-start,now()-cold,beam_size);
#else
 puts(s);fflush(stdout);
#endif
 double end=now();
 fprintf(stderr,"%.3f audio seconds | %.4f s after load | %.4f s read | %.4f s total | %.1fx | beam %d\n",n/16000.,end-start,parsed-start,end-cold,n/16000./(end-start),beam_size);
 fclose(index16->file);free(index16->off);free(index16);free(s);return 0;
}

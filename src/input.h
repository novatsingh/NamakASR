#include "media.h"
#define least(a,b) ((a)<(b)?(a):(b))
#define most(a,b) ((a)>(b)?(a):(b))
int frame_index(FILE*,int,int*,int,int*);
int decode_part(const uint8_t*,const int*,int,int,int,int,short*);
void convert_part(const short*,const float*,int,short*,int,int,int,int);
// Each worker independently decodes a bounded range with reservoir pre-roll,
// 31 samples of left context and 32 samples of right context for resampling.
typedef struct {FILE *file;unsigned char raw[820000];int *off,rate,base,wav;short *out;int pad,tail,nf,origin;float melbank[160*64];} MP3;
static int decode8(MP3 *s,int first,int last,short *x){return decode_part(s->raw,s->off,first,last,s->rate,s->base,x);}
static void convert_chunk(void *ptr,int a,int b){
 MP3 *s=ptr;
 const int span=98304,step=s->rate/100;
 short *x=mem(((U)span*3+1152*4)*2);
 for(U pos=a;pos<b;pos+=span){
   U end=least(b,pos+span);
   int start=most(31,pos*step/160+s->pad)-31;
   int stop=(end-1)*step/160+s->pad+33;
   int frame=start/1152,last=least(s->nf,(stop+1151)/1152);
   int first=frame*1152,used=(last-frame)*1152;
   if(last<=frame || used+64>span*3+1152*4 ||
      !decode8(s,frame,last,x+31)){fail("MP3 decoding error");}
   if(first<s->pad)memset(x+31,0,least(used,s->pad-first)*2);
   int keep=s->nf*1152-s->tail-first;
   if(keep<0){fail("MP3 decoding error");}
   if(keep<used)memset(x+31+keep,0,(used-keep)*2);
   memset(x+31+used,0,66);
   convert_part(x,s->melbank,step,s->out,pos,end,first-s->pad,s->origin);
 }
 free(x);
}
static unsigned rd(const unsigned char *p){unsigned v;memcpy(&v,p,4);return v;}
// Bound host memory for both compressed input and uncompressed WAV files.
typedef MP3 AudioIndex;
static AudioIndex *index16;
static short *read_audio(PathChar *path,int*count){
 FILE *f=OPENPATH(path);if(!f)fail("Cannot open input file");
 if(fseek(f,0,SEEK_END))fail("Cannot seek input");long size=ftell(f);
 if(size<12||size>268435456L)fail("Invalid file size (maximum 256 MiB)");rewind(f);
 unsigned char h[24];if(fread(h,1,12,f)!=12)fail("Short input");
 AudioIndex *s=index16=mem(sizeof(AudioIndex));s->file=f;
 if(!memcmp(h,"RIFF",4)&&!memcmp(h+8,"WAVE",4)){
  int fmt=0;
  for(U i=12;i+8<=size;){
   if(fseek(f,(long)i,SEEK_SET)||fread(h,1,8,f)!=8)break;
   U len=rd(h+4);if(i+8+len>size)break;
   if(!memcmp(h,"fmt ",4)&&len>=16){
    if(fread(h+8,1,16,f)!=16)break;
    fmt=rd(h+8)==65537&&rd(h+12)==16000&&rd(h+20)==1048578;
   }
   if(!memcmp(h,"data",4)&&fmt&&len&&!(len%2)&&len<=2*MAXS){
    s->wav=(int)i+8;*count=(int)len/2;return NULL;
   }
   i+=8+len+(len&1);
  }
  goto other_format;
 }
 rewind(f);s->off=mem(300010*4);
 int info[3]={0};int nf=frame_index(f,(int)size,s->off,300010,info);
 if(!nf)goto other_format;
 s->rate=info[0];s->pad=info[1];U samples=(U)nf*1152;
 if(samples<=s->pad+info[2])fail("Invalid MP3 delay");
 U n=((samples-s->pad-info[2])*16000+s->rate/2)/s->rate;
 if(!n||n>MAXS)fail("Expected up to 1 hour of audio");
 s->nf=nf;s->tail=info[2];
 for(int p=0;p<160;p++){
  double sum=0,c=14800./s->rate;
  for(int j=0;j<64;j++){
   double d=PI*c*(j-31-p/160.);double v=c*(d?sin(d)/d:1)*(.5-.5*cos(2*PI*j/63));
   s->melbank[p*64+j]=v;sum+=v;
  }
  for(int j=0;j<64;j++)s->melbank[p*64+j]/=sum;
 }

 *count=(int)n;return NULL;
 other_format:
#if !defined(__ANDROID__) && !defined(__wasm__) && !defined(NAMAK_WIDE_PATH)
 free(s->off);s->off=NULL;
 FILE *decoded=decode_media(path,count);
 if(decoded){fclose(s->file);s->file=decoded;s->wav=-1;return NULL;}
#endif
 fail("Unsupported or invalid audio. Install FFmpeg for additional desktop formats. Maximum decoded duration is 1 hour.");
 return NULL;
}
static void tile(void *v,int a,int b){MP3 *mp=v;convert_chunk(mp,a+mp->origin,b+mp->origin);}
static void window_pcm(AudioIndex *s,int start,int len,short *dst){
 if(s->wav){
  if(fseek(s->file,(s->wav<0?0:s->wav)+2*start,SEEK_SET)||fread(dst,2,len,s->file)!=(size_t)len)fail("Short WAV read");
  return;
 }
 int first=(int)(((U)start*s->rate/16000+s->pad)/1152);
 int stop=imin(s->nf,(int)(((U)(start+len)*s->rate/16000+s->pad)/1152)+2);
 s->base=s->off[most(0,first-33)];
 size_t bytes=s->off[stop]-s->base;
 if(bytes>sizeof s->raw||fseek(s->file,s->base,SEEK_SET)||fread(s->raw,1,bytes,s->file)!=bytes)fail("Short MP3 read");
 s->origin=start;s->out=dst;team(tile,s,len,1);
}

// Portable single-stream engine for phones, desktops and browsers.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#ifndef __wasm__
#include <setjmp.h>
#endif
#define PI 3.14159265358979323846
#define MAX_T 1500
#define MAX_BATCH 1
#define MAXS 57600000
#define NAMAK_COMPAT
#define LOCAL
typedef uint64_t U;
typedef char PathChar;
#define OPENPATH(p) fopen(p,"rb")
#ifdef __wasm__
static void fail(const char *s){ __builtin_trap(); }
#else
static jmp_buf recover;
static const char *reason;
static void fail(const char *s){ reason=s; longjmp(recover,1); }
#endif
static void *mem(size_t n){ void *p=calloc(1,n);if(!p) fail("Insufficient memory");return p; }
static void team(void(*fn)(void*,int,int),void*ctx,int n,int parallel){fn(ctx,0,n);}
static float dot(const float *a,const float *b,int n){
    float total=0;
    for(int i=0;i<n;i++)total+=a[i]*b[i];
    return total;
}
#include "ops.h"
#include "w4.h"
#include "rows.inc"
#include "features.h"
#include "encoder.inc"
#include "decoder.inc"
#include "live.h"
#ifdef __wasm__
#include "web.h"
#else
#include "input.h"
#include "boundary.inc"
#include "model_image.h"

static void load_model(const char *path){
    if(weights)return;
    FILE *file=fopen(path,"rb");
    if(!file)fail("Cannot open model checkpoint");
    unsigned char *data=NULL;
    size_t bytes=model_bytes;
    int ok=0;
    uint32_t expected=expected_crc;
    if(fseek(file,0,SEEK_END)==0){
        long size=ftell(file);
        rewind(file);
        if(size==W4_BYTES){bytes=W4_BYTES;expected=W4_CRC;}
        data=mem(bytes);
        if(size==model_bytes || size==W4_BYTES)ok=fread(data,1,bytes,file)==bytes && fgetc(file)==EOF;
        else if(size>0 && size<model_bytes)ok=expand_image(file,data,&expected);
    }
    fclose(file);
    uint32_t lut[256],sum=~0u;
    for(int j=0;j<256;j++){
        uint32_t c=j;
        for(int b=0;b<8;b++)c=(c>>1)^((c&1)?0xedb88320u:0);
        lut[j]=c;
    }
    if(ok)for(size_t i=0;i<bytes;i++)sum=lut[(sum^data[i])&255]^(sum>>8);
    if(!ok || ~sum!=expected){ free(data); fail("Model checksum failed"); }
    if(bytes==W4_BYTES)w4_init();
    weights=data;
    init_lut(); fbank_init(); init_encoder();
}
static FILE *output;
static short *pcm;
static const char *speech(const char *path,const char *source,const char *dest,const char *style){
    reason=NULL;
    if(!setjmp(recover)){
        load_model(path);
        int size=0;
        read_audio((char*)source,&size);
        output=fopen(dest,"wbx");
        if(!output)fail("Choose a new output file");
        pcm=mem(288000*sizeof(short));
        int words=0;
        for(int i=0;i<size;){
            int left=size-i,n=imin(288000,left);
            window_pcm(index16,i,n,pcm);
            if(left>288000)n=boundary(pcm,n,left>400000?192000:left/2);
            i+=n;
            int active=1;
            while(active<n && pcm[active]==pcm[0])active++;
            if(active==n)continue;
            int frames=n<16000?100:(n+80)/160;
            Feat f={pcm,n,scratch+180000};
            extract_tail(&f,0,frames);
            int steps=encode(f.f,frames,1,scratch);
            char text[MAX_STEPS*64+2];
            decode(scratch,steps,text);
            if(*text){
                if(words++)fputc(' ',output);
                fputs(text,output);
            }
        }
        fputc('\n',output);
        if(fflush(output))fail("Cannot write transcript");
    }
    if(index16){ if(index16->file)fclose(index16->file); free(index16->off); free(index16);index16=NULL; }
    if(output){ fclose(output);output=NULL;if(reason)remove(dest); }
    free(pcm);pcm=NULL;
    return reason;
}
#include "app.h"
#endif

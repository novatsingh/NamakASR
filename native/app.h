#ifdef __ANDROID__
#include <jni.h>
JNIEXPORT jstring JNICALL Java_org_namak_namakasr_MainActivity_runNative(
    JNIEnv *env,jobject self,jstring data,jstring input,jstring output,jstring style){
    const char *a=(*env)->GetStringUTFChars(env,data,NULL);
    const char *b=(*env)->GetStringUTFChars(env,input,NULL);
    const char *c=(*env)->GetStringUTFChars(env,output,NULL);
    const char *d=(*env)->GetStringUTFChars(env,style,NULL);
    const char *err=speech(a,b,c,d);
    (*env)->ReleaseStringUTFChars(env,data,a);
    (*env)->ReleaseStringUTFChars(env,input,b);
    (*env)->ReleaseStringUTFChars(env,output,c);
    (*env)->ReleaseStringUTFChars(env,style,d);
    return (*env)->NewStringUTF(env,err?err:"");
}
JNIEXPORT jstring JNICALL Java_org_namak_namakasr_MainActivity_beginLive(
        JNIEnv *env,jclass cls,jstring path){
    const char *s=(*env)->GetStringUTFChars(env,path,NULL);
    if(!s)return NULL;
    reason=NULL;
    if(!setjmp(recover)){load_model(s);live_reset();}
    (*env)->ReleaseStringUTFChars(env,path,s);
    return (*env)->NewStringUTF(env,reason?reason:"");
}
JNIEXPORT jstring JNICALL Java_org_namak_namakasr_MainActivity_feedLive(
        JNIEnv *env,jclass cls,jshortArray buf,jboolean preview){
    short frame[BLOCK];
    if(buf){
        if((*env)->GetArrayLength(env,buf)!=BLOCK)return (*env)->NewStringUTF(env,"EInvalid frame");
        (*env)->GetShortArrayRegion(env,buf,0,BLOCK,frame);
    }
    if(setjmp(recover))return (*env)->NewStringUTF(env,"ERecognition failed");
    int kind=live_feed(buf?frame:NULL,preview);
    if(!kind)return NULL;
    char result[sizeof live.text+1];
    result[0]=kind==2?'F':'P';strcpy(result+1,live.text);
    return (*env)->NewStringUTF(env,result);
}
#else
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#if defined(_WIN32) || defined(__APPLE__)
#include "microphone.h"
#endif
static void emit_event(int kind){
    if(!kind)return;
    printf("{\"start_ms\":%llu,\"end_ms\":%llu,\"final\":%s,\"text\":\"",
        (unsigned long long)live.start,(unsigned long long)live.end,kind==2?"true":"false");
    for(unsigned char *p=(unsigned char*)live.text;*p;++p){
        if(*p=='"'||*p=='\\')putchar('\\');
        if(*p>=32)putchar(*p);
    }
    puts("\"}");fflush(stdout);
}
static int stream_pcm(void){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
#endif
    fprintf(stderr,"Listening for mono PCM16 at 16000 Hz\n");fflush(stderr);
    for(;;){
        short frame[BLOCK]={0};
        size_t n=fread(frame,1,sizeof frame,stdin);
        if(ferror(stdin)||n%2){fprintf(stderr,"Invalid PCM16 input\n");return 1;}
        if(!n)break;
        emit_event(live_feed(frame,1));
    }
    emit_event(live_feed(NULL,0));
    return 0;
}
int main(int argc,char **argv){
    const char *model=getenv("NAMAKASR_MODEL");
    if(!model||!*model)model="namakasr-65m-v2.q4";
    if(argc==2&&!strcmp(argv[1],"--version")){puts("NamakASR 2.6.0 Live");return 0;}
    if(argc==2&&(!strcmp(argv[1],"--live")||!strcmp(argv[1],"--mic"))){
        if(setjmp(recover)){fprintf(stderr,"%s\n",reason);return 1;}
        load_model(model);live_reset();
        if(!strcmp(argv[1],"--live"))return stream_pcm();
#if defined(_WIN32) || defined(__APPLE__)
        return dictate();
#else
        fprintf(stderr,"Pipe PCM to --live on Linux\n");return 2;
#endif
    }
    if(argc<3||argc>4){fprintf(stderr,"namakasr --mic | --live | recording.audio transcript.txt\n");return 2;}
    const char *err=speech(model,argv[1],argv[2],argc==4?argv[3]:"natural");
    if(err){fprintf(stderr,"%s\n",err);return 1;}
    printf("Saved %s\n",argv[2]);return 0;
}
#endif

// Device callbacks only copy PCM into a single-producer/single-consumer queue.
// Keep inference off the OS audio thread. Report overload instead of dropping speech.
#include <stdatomic.h>
#define RING (1u<<18)
static short ring[RING];
static atomic_uint written,consumed;
static atomic_int broken,stopping;

static void enqueue(const short *data,unsigned count){
    if(atomic_load(&stopping))return;
    unsigned w=atomic_load(&written),r=atomic_load(&consumed);
    if(count>RING-(w-r)){atomic_store(&broken,1);return;}
    for(unsigned i=0;i<count;++i)ring[(w+i)&(RING-1)]=data[i];
    atomic_store(&written,w+count);
}

#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#include <conio.h>
static HWAVEIN mic;
static WAVEHDR headers[128];
static short audio_buffers[128][BLOCK];
static int prepared;
static unsigned next_header;
static void pump(void){
    while(next_header<prepared || (headers[next_header%128].dwFlags&WHDR_DONE)){
        WAVEHDR *h=&headers[next_header%128];
        if(next_header>=prepared)enqueue((const short*)h->lpData,h->dwBytesRecorded/2);
        if(waveInAddBuffer(mic,h,sizeof *h)){atomic_store(&broken,1);break;}
        next_header++;
    }
}
static int open_mic(void){
    WAVEFORMATEX fmt={WAVE_FORMAT_PCM,1,16000,32000,2,16,0};
    if(waveInOpen(&mic,WAVE_MAPPER,&fmt,0,0,CALLBACK_NULL))return 0;
    for(int i=0;i<128;i++){
        WAVEHDR *h=&headers[i];
        h->lpData=(char*)audio_buffers[i];h->dwBufferLength=sizeof audio_buffers[i];
        if(waveInPrepareHeader(mic,h,sizeof *h))return 0;
        prepared++;
    }
    pump();
    return !atomic_load(&broken)&&!waveInStart(mic);
}
static void close_mic(void){
    if(!mic)return;
    waveInReset(mic);
    for(int i=0;i<prepared;i++)waveInUnprepareHeader(mic,&headers[i],sizeof(WAVEHDR));
    waveInClose(mic);
}
static int stop_key(void){pump();return _kbhit()&&_getch()=='\r';}
static void idle(void){Sleep(2);}
#elif defined(__APPLE__)
#include <AudioToolbox/AudioToolbox.h>
#include <poll.h>
#include <unistd.h>
static AudioQueueRef mic;
static void receive(void *ctx,AudioQueueRef q,AudioQueueBufferRef buf,
                    const AudioTimeStamp *ts,UInt32 count,const AudioStreamPacketDescription *desc){
    enqueue(buf->mAudioData,buf->mAudioDataByteSize/2);
    if(!atomic_load(&stopping)&&AudioQueueEnqueueBuffer(q,buf,0,NULL))atomic_store(&broken,1);
}
static int open_mic(void){
    AudioStreamBasicDescription fmt={16000,kAudioFormatLinearPCM,
        kLinearPCMFormatFlagIsSignedInteger|kLinearPCMFormatFlagIsPacked,2,1,2,1,16,0};
    if(AudioQueueNewInput(&fmt,receive,NULL,NULL,NULL,0,&mic))return 0;
    for(int i=0;i<8;i++){
        AudioQueueBufferRef buf=NULL;
        if(AudioQueueAllocateBuffer(mic,BLOCK*2,&buf)||AudioQueueEnqueueBuffer(mic,buf,0,NULL))return 0;
    }
    return AudioQueueStart(mic,NULL)==0;
}
static void close_mic(void){if(mic){AudioQueueStop(mic,true);AudioQueueDispose(mic,true);}}
static int stop_key(void){struct pollfd f={STDIN_FILENO,POLLIN,0};return poll(&f,1,0)>0;}
static void idle(void){usleep(2000);}
#endif

static int dictate(void){
    if(!open_mic()){
        atomic_store(&stopping,1);close_mic();
        fprintf(stderr,"Could not start the microphone. Check input device and microphone permission.\n");
        return 1;
    }
    fprintf(stderr,"Listening locally. Press Enter to finish.\n");
    size_t width=0;
    for(;;){
        if(!atomic_load(&stopping)&&(stop_key()||atomic_load(&broken))){
            atomic_store(&stopping,1);close_mic();
        }
        unsigned r=atomic_load(&consumed),n=atomic_load(&written)-r;
        if(n<BLOCK&&!atomic_load(&stopping)){idle();continue;}
        short frame[BLOCK]={0};
        unsigned used=n<BLOCK?n:BLOCK;
        for(unsigned k=0;k<used;k++)frame[k]=ring[(r+k)&(RING-1)];
        atomic_store(&consumed,r+used);
        int kind=live_feed(used?frame:NULL,n<2*BLOCK);
        if(kind){
            size_t len=strlen(live.text);
            printf("\r%s",live.text);
            for(size_t j=len;j<width;j++)putchar(' ');
            if(kind==2&&len)putchar('\n');
            else putchar('\r');
            width=kind==2?0:len;
            fflush(stdout);
        }
        if(!used)break;
    }
    if(atomic_load(&broken)){fprintf(stderr,"Audio queue overflow or capture failure. Recording ended.\n");return 1;}
    return 0;
}

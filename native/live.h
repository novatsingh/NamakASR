// Streaming state is private to the single recognizer thread. Feed exactly
// one 20 ms block per tick. Drain the open phrase before swapping sources.
#include "schedule.h"
#define BLOCK 320
#define HORIZON 800
static struct {
    short audio[BLOCK*HORIZON];
    float level[HORIZON],peak;
    int frames,quiet,last,voiced,onset;
    uint64_t offset,start,end;
    char text[MAX_STEPS*64+3];
} live;
static void live_reset(void){memset(&live,0,sizeof live);}
static void meter(float level){
    live.peak=fmaxf(live.peak*.995f,level);
    if(level<fmaxf(40,live.peak*.035f))live.quiet++;
    else{live.quiet=0;live.voiced++;}
}
static int live_decode(int frames,int final){
    int count=frames*BLOCK;
    live.start=live.offset;
    live.end=live.start+frames*20;
    live.text[0]=0;
    // Skip sustained silence and isolated clicks.
    if(live.voiced>=2){
        int rows=frames*2;
        int floor=final?100:60;
        if(rows<floor)rows=floor;
        Feat f={live.audio,count,scratch+180000};
        extract_tail(&f,0,rows);
        int steps=encode(f.f,rows,1,scratch);
        decode(scratch,steps,live.text);
        // Punctuation and case are produced by the original decoder. Avoid
        // flashing a period after each partial word.
        size_t len=strlen(live.text);
        if(len && !final && strchr(".!?",live.text[len-1]))live.text[len-1]=0;
    }
    live.last=frames;
    if(final){
        live.offset=live.end;
        live.frames-=frames;
        memmove(live.audio,live.audio+count,live.frames*BLOCK*2);
        memmove(live.level,live.level+frames,live.frames*sizeof(float));
        live.last=live.voiced=live.quiet=live.onset=0;live.peak=0;
        for(int i=0;i<live.frames;i++){
            meter(live.level[i]);
            if(!live.onset && live.level[i]>=120)live.onset=i+1;
        }
    }
    return final?2:1;
}
static int live_feed(const short *pcm16,int preview){
    if(!pcm16)return live.frames?live_decode(live.frames,1):0;
    int i=live.frames,sum=0;
    memcpy(live.audio+i*BLOCK,pcm16,BLOCK*2);
    for(int k=0;k<BLOCK;k++)sum+=abs((int)pcm16[k]);
    meter(live.level[i]=sum/(float)BLOCK);
    int frames=++live.frames;
    if(!live.onset && live.level[i]>=120)live.onset=frames;
    int action=namak_live_tick(frames,frames-live.last,live.quiet,live.last==0);
    if(frames==HORIZON){
        int cut=700;
        float best=1e20f;
        for(int t=700;t<798;t++){
            float e=0;for(int a=t-2;a<=t+2;a++)e+=live.level[a];
            if(e<best){cut=t;best=e;}
        }
        return live_decode(cut,1);
    }
    if(action==2)return live_decode(frames,1);
    int enough=live.onset?frames-live.onset>=11:live.voiced>=25;
    if(preview && action==1 && enough && live.voiced>=2 && live.quiet<5)return live_decode(frames,0);
    return 0;
}

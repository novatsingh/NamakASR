// Stateless 3-token prediction network. A blank keeps the projected decoder state.
#include "joiner.h"
#define MAX_BEAM 8
#define MAX_STEPS 756
typedef struct{int n,ids[MAX_STEPS+4];float score,p[512];} Hyp;
typedef struct{int index,tok;float score;} Pick;
static int beam_size=4;
// Prediction depends on exactly three IDs and immutable weights. A cache
// collision just misses. Workers never share writable prediction entries.
typedef struct {int ids[3],valid;float projection[512];} Prediction;
static LOCAL Prediction recent[32];
static void predict(Hyp *a){
 const int *ids=a->ids+a->n;
 unsigned hash=(unsigned)ids[0]*961u+(unsigned)ids[1]*31u+(unsigned)ids[2];
 Prediction *slot=recent+(hash&31);
 if(slot->valid&&!memcmp(ids,slot->ids,sizeof slot->ids)){
  memcpy(a->p,slot->projection,sizeof a->p);return;
 }
 float v[512];const float *e=(float*)(weights+image_offset(embed[0])),*cw=(float*)(weights+image_offset(dconv[0]));
 const int *prefix=a->ids+a->n;
 for(int j=0;j<512;j++){
  float s=0;for(int z=0;z<4;z++)for(int k=0;k<3;k++)if(prefix[k]>=0)s+=cw[(j*4+z)*3+k]*e[prefix[k]*512+(j/4)*4+z];
  v[j]=fmaxf(s,0);
 }
 const float *w=(float*)(weights+image_offset(proj[0])),*b=(float*)(weights+image_offset(proj[1]));
 for(int j=0;j<512;j++)a->p[j]=dot(v,w+j*512,512)+b[j];
 memcpy(slot->ids,ids,sizeof slot->ids);
 memcpy(slot->projection,a->p,sizeof a->p);
 slot->valid=1;
}
static void restore(char *raw,char *text){
 char *q=raw;
 for(char *p=raw;*p;){
  if(*p=='<'&&p[1]&&p[2]=='>'&&strchr(",.!?",p[1])){*q++=p[1];p+=3;}
  else *q++=*p++;
 }*q=0;
 char *out=text,*last=NULL;int len=0;
 for(char *p=raw;*p;){
  while(*p==' ')p++;if(!*p)break;
  char *end=strchr(p,' ');if(end)*end=0;
  int cap=!strcmp(p,"<cap>"),upp=!strcmp(p,"<upp>");
  if(cap||upp||!strcmp(p,"<mix>")){
   if(last)for(int i=0;i<len;i++)if(upp||!i)last[i]=(char)toupper((unsigned char)last[i]);
   last=NULL;
  }else{
   int skip=0;char *w=p;
   for(char *s=p;*s;s++)if(*s=='<')skip=1;else if(*s=='>')skip=0;else if(!skip)*w++=*s;
   len=(int)(w-p);
   if(len){if(out!=text&&!strchr(",.!?",p[0]))*out++=' ';last=out;memcpy(out,p,len);out+=len;}
  }
  if(!end)break;p=end+1;
 }
 *out=0;
}
// The winning length-normalized path score is a ranking signal, not a probability.
static LOCAL float path_cost;
static LOCAL int token_count;
static void search(float *enc,int frames,char *text,int beam_size){
 if(frames>MAX_STEPS)fail("Encoder frame overflow");
 Hyp sets[2][MAX_BEAM]={0},*h=sets[0],*next=sets[1];
 h[0].ids[0]=h[0].ids[1]=-1;predict(h);
 const float *w=(float*)(weights+image_offset(head[0])),*bias=(float*)(weights+image_offset(head[1]));
 int count=1;
 for(int i=0;i<frames;i++){
  Pick top[MAX_BEAM];for(int b=0;b<beam_size;b++)top[b]=(Pick){0,0,-1e30f};
  float inp[MAX_BEAM][512],scores[MAX_BEAM][512];
  for(int b=0;b<count;b++)for(int u=0;u<512;u++)inp[b][u]=tanhf(enc[i*512+u]+h[b].p[u]);
  // Reuse each joiner row across the four active hypotheses.
  #ifdef NAMAK_FAST23
  if(vnni==1){
   for(int b=0;b<count;b+=4)project4(inp+b,scores+b,imin(count-b,4));
  }else
  #endif
  {
   for(int b=0;b<count;b++)for(int k=0;k<500;k++)scores[b][k]=dot(inp[b],w+k*512,512)+bias[k];
  }
  for(int b=0;b<count;b++){
   float *logits=scores[b],max=-1e30f;
   for(int k=0;k<500;k++)max=fmaxf(max,logits[k]);
   float sum=0;for(int k=0;k<500;k++)sum+=expf(logits[k]-max);
   float adj=h[b].score-max-logf(sum);
   for(int k=0;k<500;k++){
    float s=logits[k]+adj;int j=beam_size-1;if(s<=top[j].score)continue;
    while(j>0&&s>top[j-1].score){top[j]=top[j-1];j--;}top[j]=(Pick){b,k,s};
   }
  }
  int nc=0;
  for(int k=0;k<beam_size;k++){
   // Trim unlikely paths on confident frames. The second pass keeps
   // its full beam. Always retain the best path, including a blank.
   if(beam_size==4 && top[k].score<top[0].score-8.0f)break;
   Pick pick=top[k];Hyp *q=next+nc,*prev=h+pick.index;
   q->n=prev->n;memcpy(q->ids,prev->ids,(3+q->n)*sizeof(int));q->score=pick.score;
   if(pick.tok&&pick.tok!=7){q->ids[3+q->n++]=pick.tok;}
   int dup=0;for(int j=0;j<nc;j++){
    if(next[j].n==q->n&&!memcmp(next[j].ids+3,q->ids+3,q->n*4)){
     float u=next[j].score,v=q->score;
     next[j].score=fmaxf(u,v)+log1pf(expf(-fabsf(u-v)));dup=1;break;}
   }
   if(!dup){
    if(pick.tok&&pick.tok!=7){
     Hyp *reused=NULL;
     for(int z=0;z<count;z++)if(!memcmp(h[z].ids+h[z].n,q->ids+q->n,12)){reused=h+z;break;}
     if(reused)memcpy(q->p,reused->p,sizeof q->p);
     else predict(q);
    }else memcpy(q->p,prev->p,sizeof q->p);
    nc++;
   }
  }
  Hyp *swap=h;h=next;next=swap;count=nc;
 }
 int b=0;for(int i=1;i<count;i++)if(h[i].score/(h[i].n+3)>h[b].score/(h[b].n+3))b=i;
 token_count=h[b].n;path_cost=-h[b].score/(float)(h[b].n+3);
 char raw[MAX_STEPS*64+1],*s=raw;
 for(int i=0;i<h[b].n;i++){
  char *token=(char*)(weights+image_offset(vocab)+64*h[b].ids[i+3]);size_t len=strnlen(token,63);
  memcpy(s,token,len);s+=len;
 }
 *s=0;restore(raw,text);
}

static void decode(float *enc,int frames,char *text){
 search(enc,frames,text,beam_size);
 // Reuse the original encoder states. A high cost means weak support
 // for the winning path. The threshold is a heuristic, not a probability.
 if(beam_size==4 && token_count && path_cost>0.035f)
  search(enc,frames,text,8);
}

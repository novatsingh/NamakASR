#include "compact_layout.h"
typedef struct {double *sum,*sq;unsigned count;} Stats;
static Stats stats[sizeof compact_matrices/sizeof *compact_matrices];
static void save_stats(void){
 const char *path=getenv("NAMAK_CALIBRATION_OUTPUT");if(!path)return;
 FILE *f=fopen(path,"wb");if(!f)fail("Cannot write calibration");
 for(size_t i=0;i<sizeof stats/sizeof *stats;i++){
  const Mat m=compact_matrices[i];Stats *v=&stats[i];
  fwrite(&m.w,4,1,f);fwrite(&m.k,4,1,f);fwrite(&v->count,4,1,f);
  if(v->count){fwrite(v->sum,8,m.k,f);fwrite(v->sq,8,m.k,f);}
 }
 fclose(f);
}
static void collect(Job *j){
 if(j->op!=LINEAR)return;
 size_t i=0;
 while(i<sizeof stats/sizeof *stats&&compact_matrices[i].w!=j->m.w)i++;
 if(i==sizeof stats/sizeof *stats)return;
 Stats *s=stats+i;int k=j->m.k;
 if(!s->sum){s->sum=mem(k*8);s->sq=mem(k*8);}
 for(int r=0;r<j->rows;r+=4){
  s->count++;
  const float *x=j->x+(size_t)r*k;
  for(int c=0;c<k;c++){
   double a=j->v?sw(x[c],j->v==2):x[c];
   s->sum[c]+=a;s->sq[c]+=a*a;
  }
 }
}

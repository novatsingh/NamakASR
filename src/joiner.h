// Fixed packed projection using NAMAK Tensor's N/16 by K/4 layout.

static signed char packed[512*512] __attribute__((aligned(64)));
static int correction[512];
static float js[512],jb[512];
static void pack_joiner(void){
 const float *w=(float*)(weights+image_offset(head[0])),*b=(float*)(weights+image_offset(head[1]));
 for(int i=0;i<500;i++){
  const float *row=w+512*i;float peak=1e-10f;
  for(int j=0;j<512;j++)peak=fmaxf(peak,fabsf(row[j]));
  js[i]=peak/127;jb[i]=b[i];
  for(int j=0;j<512;j++){
   int q=(int)nearbyintf(row[j]*(127.f/peak));
   packed[(i/16)*8192+(j/4)*64+(i%16)*4+j%4]=q;
   correction[i]+=q;
  }
 }
}
static void project4(float x[][512],float scores[][512],int count){
 unsigned char q[4*512];
 float scale[4]={1.f/127,1.f/127,1.f/127,1.f/127};
 for(int i=0;i<count;i++)for(int j=0;j<512;j++)q[i*512+j]=(int)nearbyintf(x[i][j]*127)+127;
 // Avoid computing inactive hypotheses after pruning or prefix merging.
 #define PROJECT(rows) case rows: for(int i=0;i<512;i+=32) \
   namak_q##rows##x32(q,packed+i*512,512,512,correction+i,js+i,jb+i,scale,scores[0]+i,0); break
 switch(count){PROJECT(1);PROJECT(2);PROJECT(3);PROJECT(4);default:fail("Invalid joiner width");}
 #undef PROJECT
}

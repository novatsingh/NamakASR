
#ifndef _WIN32
// Reuse the same convolution weights across adjacent spatial positions.
NAMAK512 static void conv128(Job *a){
 int T=a->rows/19;
 for(int row=0;row<T;row++)for(int x=0;x<19;){
  int count=19-x>=3?3:1;
  float *d=a->y+(row*19+x)*128;
  if(count==3){
   __m512 z0_0=_mm512_loadu_ps(a->r+0);
   __m512 z0_1=_mm512_loadu_ps(a->r+16);
   __m512 z0_2=_mm512_loadu_ps(a->r+32);
   __m512 z0_3=_mm512_loadu_ps(a->r+48);
   __m512 z0_4=_mm512_loadu_ps(a->r+64);
   __m512 z0_5=_mm512_loadu_ps(a->r+80);
   __m512 z0_6=_mm512_loadu_ps(a->r+96);
   __m512 z0_7=_mm512_loadu_ps(a->r+112);
   __m512 z1_0=_mm512_loadu_ps(a->r+0);
   __m512 z1_1=_mm512_loadu_ps(a->r+16);
   __m512 z1_2=_mm512_loadu_ps(a->r+32);
   __m512 z1_3=_mm512_loadu_ps(a->r+48);
   __m512 z1_4=_mm512_loadu_ps(a->r+64);
   __m512 z1_5=_mm512_loadu_ps(a->r+80);
   __m512 z1_6=_mm512_loadu_ps(a->r+96);
   __m512 z1_7=_mm512_loadu_ps(a->r+112);
   __m512 z2_0=_mm512_loadu_ps(a->r+0);
   __m512 z2_1=_mm512_loadu_ps(a->r+16);
   __m512 z2_2=_mm512_loadu_ps(a->r+32);
   __m512 z2_3=_mm512_loadu_ps(a->r+48);
   __m512 z2_4=_mm512_loadu_ps(a->r+64);
   __m512 z2_5=_mm512_loadu_ps(a->r+80);
   __m512 z2_6=_mm512_loadu_ps(a->r+96);
   __m512 z2_7=_mm512_loadu_ps(a->r+112);
   for(int m=0;m<3;m++){
    const float *v=a->x+((row*1+m)*39+x*2)*32;
    const float *wt=a->z+m*12288;
    for(int k=0;k<96;k++){
     __m512 x0=_mm512_set1_ps(v[k+0]);
     __m512 x1=_mm512_set1_ps(v[k+64]);
     __m512 x2=_mm512_set1_ps(v[k+128]);
     __m512 w0=_mm512_loadu_ps(wt+k*128+0);
     z0_0=_mm512_fmadd_ps(x0,w0,z0_0);
     z1_0=_mm512_fmadd_ps(x1,w0,z1_0);
     z2_0=_mm512_fmadd_ps(x2,w0,z2_0);
     __m512 w1=_mm512_loadu_ps(wt+k*128+16);
     z0_1=_mm512_fmadd_ps(x0,w1,z0_1);
     z1_1=_mm512_fmadd_ps(x1,w1,z1_1);
     z2_1=_mm512_fmadd_ps(x2,w1,z2_1);
     __m512 w2=_mm512_loadu_ps(wt+k*128+32);
     z0_2=_mm512_fmadd_ps(x0,w2,z0_2);
     z1_2=_mm512_fmadd_ps(x1,w2,z1_2);
     z2_2=_mm512_fmadd_ps(x2,w2,z2_2);
     __m512 w3=_mm512_loadu_ps(wt+k*128+48);
     z0_3=_mm512_fmadd_ps(x0,w3,z0_3);
     z1_3=_mm512_fmadd_ps(x1,w3,z1_3);
     z2_3=_mm512_fmadd_ps(x2,w3,z2_3);
     __m512 w4=_mm512_loadu_ps(wt+k*128+64);
     z0_4=_mm512_fmadd_ps(x0,w4,z0_4);
     z1_4=_mm512_fmadd_ps(x1,w4,z1_4);
     z2_4=_mm512_fmadd_ps(x2,w4,z2_4);
     __m512 w5=_mm512_loadu_ps(wt+k*128+80);
     z0_5=_mm512_fmadd_ps(x0,w5,z0_5);
     z1_5=_mm512_fmadd_ps(x1,w5,z1_5);
     z2_5=_mm512_fmadd_ps(x2,w5,z2_5);
     __m512 w6=_mm512_loadu_ps(wt+k*128+96);
     z0_6=_mm512_fmadd_ps(x0,w6,z0_6);
     z1_6=_mm512_fmadd_ps(x1,w6,z1_6);
     z2_6=_mm512_fmadd_ps(x2,w6,z2_6);
     __m512 w7=_mm512_loadu_ps(wt+k*128+112);
     z0_7=_mm512_fmadd_ps(x0,w7,z0_7);
     z1_7=_mm512_fmadd_ps(x1,w7,z1_7);
     z2_7=_mm512_fmadd_ps(x2,w7,z2_7);
    }
   }
   _mm512_storeu_ps(d+0,z0_0);
   _mm512_storeu_ps(d+16,z0_1);
   _mm512_storeu_ps(d+32,z0_2);
   _mm512_storeu_ps(d+48,z0_3);
   _mm512_storeu_ps(d+64,z0_4);
   _mm512_storeu_ps(d+80,z0_5);
   _mm512_storeu_ps(d+96,z0_6);
   _mm512_storeu_ps(d+112,z0_7);
   _mm512_storeu_ps(d+128,z1_0);
   _mm512_storeu_ps(d+144,z1_1);
   _mm512_storeu_ps(d+160,z1_2);
   _mm512_storeu_ps(d+176,z1_3);
   _mm512_storeu_ps(d+192,z1_4);
   _mm512_storeu_ps(d+208,z1_5);
   _mm512_storeu_ps(d+224,z1_6);
   _mm512_storeu_ps(d+240,z1_7);
   _mm512_storeu_ps(d+256,z2_0);
   _mm512_storeu_ps(d+272,z2_1);
   _mm512_storeu_ps(d+288,z2_2);
   _mm512_storeu_ps(d+304,z2_3);
   _mm512_storeu_ps(d+320,z2_4);
   _mm512_storeu_ps(d+336,z2_5);
   _mm512_storeu_ps(d+352,z2_6);
   _mm512_storeu_ps(d+368,z2_7);
  }else{
   __m512 z0_0=_mm512_loadu_ps(a->r+0);
   __m512 z0_1=_mm512_loadu_ps(a->r+16);
   __m512 z0_2=_mm512_loadu_ps(a->r+32);
   __m512 z0_3=_mm512_loadu_ps(a->r+48);
   __m512 z0_4=_mm512_loadu_ps(a->r+64);
   __m512 z0_5=_mm512_loadu_ps(a->r+80);
   __m512 z0_6=_mm512_loadu_ps(a->r+96);
   __m512 z0_7=_mm512_loadu_ps(a->r+112);
   for(int m=0;m<3;m++){
    const float *v=a->x+((row*1+m)*39+x*2)*32;
    const float *wt=a->z+m*12288;
    for(int k=0;k<96;k++){
     __m512 x0=_mm512_set1_ps(v[k+0]);
     __m512 w0=_mm512_loadu_ps(wt+k*128+0);
     z0_0=_mm512_fmadd_ps(x0,w0,z0_0);
     __m512 w1=_mm512_loadu_ps(wt+k*128+16);
     z0_1=_mm512_fmadd_ps(x0,w1,z0_1);
     __m512 w2=_mm512_loadu_ps(wt+k*128+32);
     z0_2=_mm512_fmadd_ps(x0,w2,z0_2);
     __m512 w3=_mm512_loadu_ps(wt+k*128+48);
     z0_3=_mm512_fmadd_ps(x0,w3,z0_3);
     __m512 w4=_mm512_loadu_ps(wt+k*128+64);
     z0_4=_mm512_fmadd_ps(x0,w4,z0_4);
     __m512 w5=_mm512_loadu_ps(wt+k*128+80);
     z0_5=_mm512_fmadd_ps(x0,w5,z0_5);
     __m512 w6=_mm512_loadu_ps(wt+k*128+96);
     z0_6=_mm512_fmadd_ps(x0,w6,z0_6);
     __m512 w7=_mm512_loadu_ps(wt+k*128+112);
     z0_7=_mm512_fmadd_ps(x0,w7,z0_7);
    }
   }
   _mm512_storeu_ps(d+0,z0_0);
   _mm512_storeu_ps(d+16,z0_1);
   _mm512_storeu_ps(d+32,z0_2);
   _mm512_storeu_ps(d+48,z0_3);
   _mm512_storeu_ps(d+64,z0_4);
   _mm512_storeu_ps(d+80,z0_5);
   _mm512_storeu_ps(d+96,z0_6);
   _mm512_storeu_ps(d+112,z0_7);
  }
  x+=count;
 }
 namak_act(a->y,a->y,a->rows*a->n,0);
}
NAMAK512 static void conv32(Job *a){
 int T=a->rows/39;
 for(int row=0;row<T;row++)for(int x=0;x<39;){
  int count=39-x>=8?8:1;
  float *d=a->y+(row*39+x)*32;
  if(count==8){
   __m512 z0_0=_mm512_loadu_ps(a->r+0);
   __m512 z0_1=_mm512_loadu_ps(a->r+16);
   __m512 z1_0=_mm512_loadu_ps(a->r+0);
   __m512 z1_1=_mm512_loadu_ps(a->r+16);
   __m512 z2_0=_mm512_loadu_ps(a->r+0);
   __m512 z2_1=_mm512_loadu_ps(a->r+16);
   __m512 z3_0=_mm512_loadu_ps(a->r+0);
   __m512 z3_1=_mm512_loadu_ps(a->r+16);
   __m512 z4_0=_mm512_loadu_ps(a->r+0);
   __m512 z4_1=_mm512_loadu_ps(a->r+16);
   __m512 z5_0=_mm512_loadu_ps(a->r+0);
   __m512 z5_1=_mm512_loadu_ps(a->r+16);
   __m512 z6_0=_mm512_loadu_ps(a->r+0);
   __m512 z6_1=_mm512_loadu_ps(a->r+16);
   __m512 z7_0=_mm512_loadu_ps(a->r+0);
   __m512 z7_1=_mm512_loadu_ps(a->r+16);
   for(int m=0;m<3;m++){
    const float *v=a->x+((row*2+m)*80+x*2)*8;
    const float *wt=a->z+m*768;
    for(int k=0;k<24;k++){
     __m512 x0=_mm512_set1_ps(v[k+0]);
     __m512 x1=_mm512_set1_ps(v[k+16]);
     __m512 x2=_mm512_set1_ps(v[k+32]);
     __m512 x3=_mm512_set1_ps(v[k+48]);
     __m512 x4=_mm512_set1_ps(v[k+64]);
     __m512 x5=_mm512_set1_ps(v[k+80]);
     __m512 x6=_mm512_set1_ps(v[k+96]);
     __m512 x7=_mm512_set1_ps(v[k+112]);
     __m512 w0=_mm512_loadu_ps(wt+k*32+0);
     z0_0=_mm512_fmadd_ps(x0,w0,z0_0);
     z1_0=_mm512_fmadd_ps(x1,w0,z1_0);
     z2_0=_mm512_fmadd_ps(x2,w0,z2_0);
     z3_0=_mm512_fmadd_ps(x3,w0,z3_0);
     z4_0=_mm512_fmadd_ps(x4,w0,z4_0);
     z5_0=_mm512_fmadd_ps(x5,w0,z5_0);
     z6_0=_mm512_fmadd_ps(x6,w0,z6_0);
     z7_0=_mm512_fmadd_ps(x7,w0,z7_0);
     __m512 w1=_mm512_loadu_ps(wt+k*32+16);
     z0_1=_mm512_fmadd_ps(x0,w1,z0_1);
     z1_1=_mm512_fmadd_ps(x1,w1,z1_1);
     z2_1=_mm512_fmadd_ps(x2,w1,z2_1);
     z3_1=_mm512_fmadd_ps(x3,w1,z3_1);
     z4_1=_mm512_fmadd_ps(x4,w1,z4_1);
     z5_1=_mm512_fmadd_ps(x5,w1,z5_1);
     z6_1=_mm512_fmadd_ps(x6,w1,z6_1);
     z7_1=_mm512_fmadd_ps(x7,w1,z7_1);
    }
   }
   _mm512_storeu_ps(d+0,z0_0);
   _mm512_storeu_ps(d+16,z0_1);
   _mm512_storeu_ps(d+32,z1_0);
   _mm512_storeu_ps(d+48,z1_1);
   _mm512_storeu_ps(d+64,z2_0);
   _mm512_storeu_ps(d+80,z2_1);
   _mm512_storeu_ps(d+96,z3_0);
   _mm512_storeu_ps(d+112,z3_1);
   _mm512_storeu_ps(d+128,z4_0);
   _mm512_storeu_ps(d+144,z4_1);
   _mm512_storeu_ps(d+160,z5_0);
   _mm512_storeu_ps(d+176,z5_1);
   _mm512_storeu_ps(d+192,z6_0);
   _mm512_storeu_ps(d+208,z6_1);
   _mm512_storeu_ps(d+224,z7_0);
   _mm512_storeu_ps(d+240,z7_1);
  }else{
   __m512 z0_0=_mm512_loadu_ps(a->r+0);
   __m512 z0_1=_mm512_loadu_ps(a->r+16);
   for(int m=0;m<3;m++){
    const float *v=a->x+((row*2+m)*80+x*2)*8;
    const float *wt=a->z+m*768;
    for(int k=0;k<24;k++){
     __m512 x0=_mm512_set1_ps(v[k+0]);
     __m512 w0=_mm512_loadu_ps(wt+k*32+0);
     z0_0=_mm512_fmadd_ps(x0,w0,z0_0);
     __m512 w1=_mm512_loadu_ps(wt+k*32+16);
     z0_1=_mm512_fmadd_ps(x0,w1,z0_1);
    }
   }
   _mm512_storeu_ps(d+0,z0_0);
   _mm512_storeu_ps(d+16,z0_1);
  }
  x+=count;
 }
 namak_act(a->y,a->y,a->rows*a->n,0);
}

NAMAK512 static void namak_dw2(Job *j,int first,int last){
 for(int i=first;i<last;i++){
  int x=i%19,y=i/19;
  __m512 z[8];
  for(int l=0;l<8;l++)z[l]=_mm512_loadu_ps(j->r+16*l);
  for(int dy=(y<3?-y:-3);dy<=imin(3,j->t-y-1);dy++){
   for(int dx=(x<3?-x:-3);dx<=imin(3,18-x);dx++){
    const float *v=j->x+(i+dy*19+dx)*128;
    const float *w=j->z+((dy+3)*7+dx+3)*128;
    for(int l=0;l<8;l++)z[l]=_mm512_fmadd_ps(_mm512_loadu_ps(v+16*l),_mm512_loadu_ps(w+16*l),z[l]);
   }
  }
  for(int l=0;l<8;l++)_mm512_storeu_ps(j->y+i*128+16*l,z[l]);
 }
}
#endif

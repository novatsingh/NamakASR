NAMAK512 static void namak_q1x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q2x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q3x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 __m512i v2_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_1):"v"(x2),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[2])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q4x32(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 __m512i base1=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+16));
 __m512i v0_1=base1;
 __m512i v1_1=base1;
 __m512i v2_1=base1;
 __m512i v3_1=base1;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  __m512i w1=_mm512_loadu_si512(w+16*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_1):"v"(x0),"v"(w1));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_1):"v"(x1),"v"(w1));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_1):"v"(x2),"v"(w1));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_1):"v"(x3),"v"(w1));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 __m512 sc1=_mm512_loadu_ps(scale+16),b1=_mm512_loadu_ps(bias+16);
 {float *dst=y+0*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[0])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[1])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[2])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+16;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_1),_mm512_mul_ps(sc1,_mm512_set1_ps(row[3])),b1);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}
NAMAK512 static void namak_q4x16(const unsigned char*q,const signed char*w,
 int k,int stride,const int*sum,const float*scale,const float*bias,const float*row,float*y,int add){
 __m512i base0=_mm512_mullo_epi32(_mm512_set1_epi32(-127),_mm512_loadu_si512(sum+0));
 __m512i v0_0=base0;
 __m512i v1_0=base0;
 __m512i v2_0=base0;
 __m512i v3_0=base0;
 for(int j=0;j<k;j+=4){
  __m512i w0=_mm512_loadu_si512(w+0*k+16*j);
  int u0;memcpy(&u0,q+0*k+j,4);__m512i x0=_mm512_set1_epi32(u0);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v0_0):"v"(x0),"v"(w0));
  int u1;memcpy(&u1,q+1*k+j,4);__m512i x1=_mm512_set1_epi32(u1);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v1_0):"v"(x1),"v"(w0));
  int u2;memcpy(&u2,q+2*k+j,4);__m512i x2=_mm512_set1_epi32(u2);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v2_0):"v"(x2),"v"(w0));
  int u3;memcpy(&u3,q+3*k+j,4);__m512i x3=_mm512_set1_epi32(u3);
  __asm__("vpdpbusd %2,%1,%0" : "+v"(v3_0):"v"(x3),"v"(w0));
 }
 __m512 sc0=_mm512_loadu_ps(scale+0),b0=_mm512_loadu_ps(bias+0);
 {float *dst=y+0*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v0_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[0])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+1*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v1_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[1])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+2*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v2_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[2])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
 {float *dst=y+3*stride+0;__m512 z=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v3_0),_mm512_mul_ps(sc0,_mm512_set1_ps(row[3])),b0);_mm512_storeu_ps(dst,add?_mm512_add_ps(z,_mm512_loadu_ps(dst)):z);}
}

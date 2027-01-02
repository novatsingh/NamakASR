// Native blocked W4A8 projection. Decode only the current output tile.
// Nibbles 0/1 share the same input position across adjacent output pairs.
// Shuffles operate on independent 128-bit lanes, one 16-entry table per lane.
NAMAK512 static inline void w4_decode512(const Job *a,int col,signed char *out){
    const Mat m=a->m;
    const int g=a->group;
    const unsigned char *tab=a->model+m.w+col*16/g;
    const unsigned char *p=a->model+m.w+m.n*16/g+col*m.k/2;
    const __m512i mask=_mm512_set1_epi8(15);
    const __m512i t0=_mm512_loadu_si512(tab),t1=_mm512_loadu_si512(tab+64*(1/g));
    const __m512i t2=_mm512_loadu_si512(tab+64*(2/g)),t3=_mm512_loadu_si512(tab+64*(3/g));
    for(int j=0;j<m.k;j+=16,p+=128,out+=256){
        __m512i x=_mm512_loadu_si512(p),y=_mm512_loadu_si512(p+64);
        __m512i a0=_mm512_shuffle_epi8(t0,_mm512_and_si512(x,mask));
        __m512i a1=_mm512_shuffle_epi8(t1,_mm512_and_si512(y,mask));
        __m512i a2=_mm512_shuffle_epi8(t2,_mm512_and_si512(_mm512_srli_epi16(x,4),mask));
        __m512i a3=_mm512_shuffle_epi8(t3,_mm512_and_si512(_mm512_srli_epi16(y,4),mask));
        __m512i l=_mm512_unpacklo_epi32(a0,a1),r=_mm512_unpacklo_epi32(a2,a3);
        __m512i u=_mm512_unpackhi_epi32(a0,a1),v=_mm512_unpackhi_epi32(a2,a3);
        _mm512_storeu_si512(out,_mm512_unpacklo_epi64(l,r));
        _mm512_storeu_si512(out+64,_mm512_unpackhi_epi64(l,r));
        _mm512_storeu_si512(out+128,_mm512_unpacklo_epi64(u,v));
        _mm512_storeu_si512(out+192,_mm512_unpackhi_epi64(u,v));
    }
}
static inline void w4_decode256(const Job *a,int col,signed char *out){
    Mat m=a->m;
    int g=a->group;
    const __m256i mask=_mm256_set1_epi8(15);
    for(int half=0;half<2;half++){
        const unsigned char *tab=a->model+m.w+col*16/g+32*half;
        const unsigned char *p=a->model+m.w+m.n*16/g+col*m.k/2+32*half;
        __m256i t[4];
        for(int i=0;i<4;i++)t[i]=_mm256_loadu_si256((const __m256i*)(tab+64*(i/g)));
        for(int j=0;j<m.k;j+=16,p+=128){
            __m256i x=_mm256_loadu_si256((const __m256i*)p);
            __m256i y=_mm256_loadu_si256((const __m256i*)(p+64));
            __m256i a0=_mm256_shuffle_epi8(t[0],_mm256_and_si256(x,mask));
            __m256i a1=_mm256_shuffle_epi8(t[1],_mm256_and_si256(y,mask));
            __m256i a2=_mm256_shuffle_epi8(t[2],_mm256_and_si256(_mm256_srli_epi16(x,4),mask));
            __m256i a3=_mm256_shuffle_epi8(t[3],_mm256_and_si256(_mm256_srli_epi16(y,4),mask));
            __m256i l=_mm256_unpacklo_epi32(a0,a1),r=_mm256_unpacklo_epi32(a2,a3);
            __m256i u=_mm256_unpackhi_epi32(a0,a1),v=_mm256_unpackhi_epi32(a2,a3);
            __m256i *dest=(__m256i*)(out+j*16+half*32);
            _mm256_storeu_si256(dest,_mm256_unpacklo_epi64(l,r));
            _mm256_storeu_si256(dest+2,_mm256_unpackhi_epi64(l,r));
            _mm256_storeu_si256(dest+4,_mm256_unpacklo_epi64(u,v));
            _mm256_storeu_si256(dest+6,_mm256_unpackhi_epi64(u,v));
        }
    }
}
static void w4_avx2(Job *a){
    _Alignas(64) signed char tile[16*1920];
    Job local=*a;
    if(a->m.k>1920)fail("Unsupported W4 width");
    local.tile=tile;
    for(int col=0;col<a->m.n;col+=16){
        w4_decode256(a,col,tile);
        local.tile_col=col;
        for(int row=0;row<a->rows;row+=4){
            int index=(row/4)*(a->m.n/16)+col/16;
            if(vnni==2)qintel(&local,index,index+1);
            else q256(&local,index,index+1);
        }
    }
}

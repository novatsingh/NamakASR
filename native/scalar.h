// A Q8 tile contains four input weights per output channel, with 16
// channels interleaved. Accumulate signed products directly, without the
// unsigned activation offset used by the x86 dot product instructions.
static void project_scalar(Job *a){
    const Mat m=a->m;
    const float *bias=wt(a,m.bias), *scale_w=wt(a,m.s);
    for(int row=0;row<a->rows;++row){
        const float *x=a->x+row*m.k;
        float peak=1e-7f;
        for(int k=0;k<m.k;k++)peak=fmaxf(peak,fabsf(x[k]));
        int8_t *q=(int8_t*)a->qx;
        float inv=63.f/peak;
        for(int k=0;k<m.k;k++)q[k]=(int8_t)nearbyintf(x[k]*inv);
        for(int col=0;col<m.n;col+=16){
            const int8_t *w=(const int8_t*)(a->model+m.w+col*m.k);
            int8_t tile[16*1920];
            if(a->group){
                if(m.k>1920)fail("Unsupported W4 width");
                w4_scalar(a,col,tile);w=tile;
            }
            int sum[16]={0};
            for(int k=0;k<m.k;k+=4,w+=64){
                for(int j=0;j<16;j++){
                    sum[j]+=q[k]*w[4*j]+q[k+1]*w[4*j+1]+q[k+2]*w[4*j+2]+q[k+3]*w[4*j+3];
                }
            }
            float *y=a->y+row*m.n+col;
            for(int j=0;j<16;j++){
                float z=bias[col+j]+sum[j]*(scale_w[col+j]*(peak/63.f));
                y[j]=a->u?y[j]+z:z;
            }
        }
    }
}

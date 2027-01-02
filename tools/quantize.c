// Integer scalar codebooks for groups of signed INT8 weights.
// Fit histogram intervals by weighted least squares using two initializations.
#include <stdint.h>
#include <math.h>
#include <string.h>

static int mean(const double *prefix,const double *sums,int a,int b,int prev){
    double count=prefix[b]-prefix[a];
    return count>0?(int)floor((sums[b]-sums[a])/count+.5):prev;
}
static void fit(const double *hist,const double *p,const double *s,int lo,int hi,int mode,int *centers){
    int j=lo;
    for(int c=0;c<16;c++){
        if(mode==0)centers[c]=lo+(hi-lo)*c/15;
        else{
            while(j<hi&&p[j+1]<p[256]*(c+.5)/16)j++;
            centers[c]=j;
        }
    }
    for(int iter=0;iter<80;iter++){
        int old[16];memcpy(old,centers,sizeof old);
        int a=0;
        for(int i=0;i<16;i++){
            int b=(i==15)?256:((old[i]+old[i+1])/2+1);
            centers[i]=mean(p,s,a,b,old[i]);a=b;
        }
        if(!memcmp(old,centers,sizeof old))break;
    }
}
static double assign(const double *hist,const int *centers,unsigned char *map){
    double err=0;
    int j=0;
    for(int i=0;i<256;i++){
        while(j<15&&i>(centers[j]+centers[j+1])/2)j++;
        map[i]=j;
        double d=i-centers[j];err+=hist[i]*d*d;
    }
    return err;
}
void quantize(const int8_t *row,int k,int n,int group,const float *scales,const float *importance,
              int8_t *lut,unsigned char *codes){
    for(int a=0;a<n;a+=group){
        double h[256]={0},p[257]={0},s[257]={0};
        int lo=255,hi=0,c[16],best[16];
        unsigned char map[256];
        for(int r=a;r<a+group;r++){
            double weight=(double)scales[r]*scales[r];
            for(int i=0;i<k;i++){
                int v=row[r*k+i]+128;h[v]+=weight*importance[i];
                if(v<lo)lo=v;
                if(v>hi)hi=v;
            }
        }
        for(int i=0;i<256;i++){p[i+1]=p[i]+h[i];s[i+1]=s[i]+h[i]*i;}
        double lowest=INFINITY;
        for(int mode=0;mode<2;mode++){
            fit(h,p,s,lo,hi,mode,c);
            double err=assign(h,c,map);
            if(err<lowest){lowest=err;memcpy(best,c,sizeof best);}
        }
        assign(h,best,map);
        for(int i=0;i<16;i++)lut[(a/group)*16+i]=best[i]-128;
        for(int r=a;r<a+group;r++)
            for(int i=0;i<k;i++)codes[r*k+i]=map[row[r*k+i]+128];
    }
}

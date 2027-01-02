// Packed checkpoint loading. Expand once, then reuse the established INT8 operators.
// Accept the compact checkpoint selected on the development set.
#include "compact_layout.h"
static uint32_t image_u32(const unsigned char *p){
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static int approved_image(uint32_t crc){
    return crc==423713836U || crc==791792991U;
}
static int image_read(FILE *file,unsigned char *out,size_t n){
    return fread(out,1,n,file)==n;
}
static int expand_image(FILE *file,unsigned char *out,uint32_t *expected){
    unsigned char header[16];
    if(!image_read(file,header,sizeof header) || memcmp(header,"NAK4v1\0\0",8) ||
        image_u32(header+8)!=(uint32_t)model_bytes || !approved_image(image_u32(header+12)))return 0;
    *expected=image_u32(header+12);
    size_t prev=0;
    for(size_t i=0;i<sizeof compact_matrices/sizeof *compact_matrices;i++){
        Mat m=compact_matrices[i];
        if(!image_read(file,out+prev,m.w-prev))return 0;
        int group=fgetc(file);
        size_t len=(size_t)m.k*m.n;
        if(group==0){
            if(!image_read(file,out+m.w,len))return 0;
        }else{
            if((group!=1&&group!=2&&group!=4&&group!=8&&group!=16)||m.n%group)return 0;
            unsigned char lut[1920*16],row[2432/2];
            if((size_t)m.n/group*16>sizeof lut||m.k/2>(int)sizeof row)return 0;
            if(!image_read(file,lut,(size_t)m.n/group*16))return 0;
            for(int r=0;r<m.n;r++){
                const unsigned char *table=lut+r/group*16;
                if(!image_read(file,row,m.k/2))return 0;
                unsigned char *dest=out+m.w+(size_t)(r/16)*16*m.k+(r%16)*4;
                for(int j=0;j<m.k/4;j++){
                    unsigned a=row[2*j],b=row[2*j+1];
                    dest[64*j]=table[a&15];
                    dest[64*j+1]=table[a>>4];
                    dest[64*j+2]=table[b&15];
                    dest[64*j+3]=table[b>>4];
                }
            }
        }
        prev=(size_t)m.w+len;
    }
    return image_read(file,out+prev,model_bytes-prev)&&fgetc(file)==EOF&&!ferror(file);
}

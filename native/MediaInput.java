package org.namak.namakasr;

import android.media.*;
import java.io.*;
import java.nio.*;

// Decode the first audio track with Android's installed codecs. Keep only a
// bounded raw mono file on disk, then resample with a windowed-sinc filter.
final class MediaInput {
    static final int RATE=16000, MAX=3600*RATE, PHASES=128, TAPS=32;
    private int rate=0, channels=0, encoding=AudioFormat.ENCODING_PCM_16BIT;
    private long frames=0;

    private void format(MediaFormat f)throws IOException {
        int r=f.getInteger(MediaFormat.KEY_SAMPLE_RATE);
        int c=f.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
        int e=f.containsKey(MediaFormat.KEY_PCM_ENCODING)
            ? f.getInteger(MediaFormat.KEY_PCM_ENCODING):AudioFormat.ENCODING_PCM_16BIT;
        if(r<4000||r>384000||c<1||c>32)throw new IOException("Unsupported audio layout");
        if(frames!=0&&(rate!=r||channels!=c||encoding!=e))throw new IOException("Audio layout changed mid-stream");
        rate=r;channels=c;encoding=e;
    }

    private void pcm(ByteBuffer b,DataOutputStream out)throws IOException{
        b.order(ByteOrder.LITTLE_ENDIAN);
        int width;
        switch(encoding){
            case AudioFormat.ENCODING_PCM_8BIT: width=1;break;
            case AudioFormat.ENCODING_PCM_16BIT: width=2;break;
            case AudioFormat.ENCODING_PCM_24BIT_PACKED: width=3;break;
            case AudioFormat.ENCODING_PCM_FLOAT:
            case AudioFormat.ENCODING_PCM_32BIT: width=4;break;
            default:throw new IOException("Unsupported PCM encoding");
        }
        if(channels<1||b.remaining()%(width*channels)!=0)throw new IOException("Incomplete PCM frame");
        long count=b.remaining()/(width*channels);
        if(frames+count>(long)rate*3600)throw new IOException("Maximum audio duration is one hour");
        while(b.hasRemaining()){
            double sum=0;
            for(int ch=0;ch<channels;ch++){
                switch(encoding){
                    case AudioFormat.ENCODING_PCM_8BIT:sum+=((b.get()&255)-128)*256;break;
                    case AudioFormat.ENCODING_PCM_16BIT:sum+=b.getShort();break;
                    case AudioFormat.ENCODING_PCM_24BIT_PACKED:sum+=((b.get()&255)|(b.get()&255)<<8|b.get()<<16)/256.;break;
                    case AudioFormat.ENCODING_PCM_32BIT:sum+=b.getInt()/65536.;break;
                    default:float f=b.getFloat();sum+=Float.isFinite(f)?f*32768.:0;break;
                }
            }
            int v=(int)Math.max(-32768,Math.min(32767,Math.round(sum/channels)));
            out.writeByte(v);out.writeByte(v>>8);
        }
        frames+=count;
    }

    private void decode(File input,File raw)throws IOException{
        MediaExtractor ex=new MediaExtractor();
        MediaCodec codec=null;
        boolean started=false;
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(raw)))){
            ex.setDataSource(input.getAbsolutePath());
            MediaFormat f=null;
            for(int i=0;i<ex.getTrackCount();i++){
                MediaFormat candidate=ex.getTrackFormat(i);
                String mime=candidate.getString(MediaFormat.KEY_MIME);
                if(mime!=null&&mime.startsWith("audio/")){ex.selectTrack(i);f=candidate;break;}
            }
            if(f==null)throw new IOException("No audio track");
            String mime=f.getString(MediaFormat.KEY_MIME);
            if("audio/raw".equals(mime)){
                format(f);
                ByteBuffer b=ByteBuffer.allocateDirect(1048576);
                for(;;){
                    b.clear();
                    long size=android.os.Build.VERSION.SDK_INT>=28?ex.getSampleSize():0;
                    if(size<0)break;
                    if(size>b.capacity())throw new IOException("PCM packet too large");
                    int n=ex.readSampleData(b,0);
                    if(n<0)break;
                    b.position(0);b.limit(n);pcm(b,out);ex.advance();
                }
            }else{
                codec=MediaCodec.createDecoderByType(mime);
                codec.configure(f,null,null,0);codec.start();started=true;
                boolean ended=false,done=false;
                MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();
                long progress=android.os.SystemClock.elapsedRealtime();
                while(!done){
                    if(!ended){
                        int i=codec.dequeueInputBuffer(10000);
                        if(i>=0){
                            ByteBuffer b=codec.getInputBuffer(i);
                            if(b==null)throw new IOException("Decoder input unavailable");
                            b.clear();
                            if(android.os.Build.VERSION.SDK_INT>=28&&ex.getSampleSize()>b.capacity())throw new IOException("Compressed packet too large");
                            int n=ex.readSampleData(b,0);
                            if(n<0){codec.queueInputBuffer(i,0,0,0,MediaCodec.BUFFER_FLAG_END_OF_STREAM);ended=true;}
                            else{codec.queueInputBuffer(i,0,n,ex.getSampleTime(),0);ex.advance();}
                            progress=android.os.SystemClock.elapsedRealtime();
                        }
                    }
                    int i=codec.dequeueOutputBuffer(info,10000);
                    if(i==MediaCodec.INFO_OUTPUT_FORMAT_CHANGED){
                        format(codec.getOutputFormat());progress=android.os.SystemClock.elapsedRealtime();
                    }else if(i>=0){
                        try{
                            if(info.size>0&&(info.flags&MediaCodec.BUFFER_FLAG_CODEC_CONFIG)==0){
                                if(rate==0)format(codec.getOutputFormat(i));
                                ByteBuffer b=codec.getOutputBuffer(i);
                                if(b==null)throw new IOException("Decoder output unavailable");
                                b.position(info.offset);b.limit(info.offset+info.size);
                                pcm(b.slice(),out);
                            }
                            done=(info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0;
                        }finally{codec.releaseOutputBuffer(i,false);}
                        progress=android.os.SystemClock.elapsedRealtime();
                    }
                    if(android.os.SystemClock.elapsedRealtime()-progress>30000)throw new IOException("Audio decoder stalled");
                }
            }
        }finally{
            if(codec!=null){try{if(started)codec.stop();}finally{codec.release();}}
            ex.release();
        }
        if(frames==0)throw new IOException("No audio samples");
    }

    private static void le16(DataOutputStream out,int x)throws IOException{out.writeByte(x);out.writeByte(x>>8);}
    private static void le32(DataOutputStream out,int x)throws IOException{le16(out,x);le16(out,x>>16);}
    private void resample(File raw,File target)throws IOException{
        int count=(int)((frames*RATE+rate/2)/rate);
        if(count<1||count>MAX)throw new IOException("Invalid decoded duration");
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(raw)));
            DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(target)))){
            out.writeBytes("RIFF");le32(out,36+2*count);out.writeBytes("WAVEfmt ");le32(out,16);
            le16(out,1);le16(out,1);le32(out,RATE);le32(out,2*RATE);le16(out,2);le16(out,16);
            out.writeBytes("data");le32(out,2*count);
            if(rate==RATE){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)out.write(b,0,n);return;}
            double[][] filter=new double[PHASES][TAPS];
            double cutoff=.94*Math.min(1.,RATE/(double)rate);
            for(int p=0;p<PHASES;p++){
                double total=0;
                for(int k=0;k<TAPS;k++){
                    double x=Math.PI*cutoff*(k-15-p/(double)PHASES);
                    double t=cutoff*(x==0?1:Math.sin(x)/x)*(.5-.5*Math.cos(2*Math.PI*k/(TAPS-1)));
                    filter[p][k]=t;total+=t;
                }
                for(int k=0;k<TAPS;k++)filter[p][k]/=total;
            }
            short[] ring=new short[64];long read=0;
            for(int i=0;i<count;i++){
                long pos=(long)i*rate,base=pos/RATE;
                int phase=(int)((pos%RATE)*PHASES/RATE);
                while(read<=base+16&&read<frames){
                    ring[(int)(read&63)]=(short)(in.readUnsignedByte()|(in.readUnsignedByte()<<8));read++;
                }
                double value=0;
                for(int k=0;k<TAPS;k++){
                    long j=base+k-15;
                    if(j>=0&&j<frames)value+=ring[(int)(j&63)]*filter[phase][k];
                }
                le16(out,(int)Math.max(-32768,Math.min(32767,Math.round(value))));
            }
        }
    }
    static void normalize(File input,File output)throws IOException {
        File raw=File.createTempFile("namak-pcm-",".raw",output.getParentFile());
        try{MediaInput a=new MediaInput();a.decode(input,raw);a.resample(raw,output);}
        finally{raw.delete();}
    }
}

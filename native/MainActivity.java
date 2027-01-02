package org.namak.namakasr;

import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.concurrent.*;

public final class MainActivity extends Activity {
    static { System.loadLibrary("speech"); }
    private static final String MIC=android.Manifest.permission.RECORD_AUDIO;
    private static final int BG=0xff091019, CARD=0xff152231, LIGHT=0xffeff6ff, MUTED=0xffb8c6d9, ACCENT=0xff91d6ff;
    private static final ExecutorService WORKER=Executors.newSingleThreadExecutor(
        r -> new Thread(null,r,"Speech",16*1024*1024));
    private static native String runNative(String data,String source,String output,String style);
    private static native String beginLive(String model);
    private static native String feedLive(short[] frame,boolean preview);
    private TextView status,result;
    private Button mic,demo,go,choose,save;
    private LinearLayout body;
    private Uri input;
    private volatile boolean stopped;
    private boolean streaming;
    private int dp(int px){return Math.round(px*getResources().getDisplayMetrics().density);}
    private GradientDrawable bg(int color){
        GradientDrawable g=new GradientDrawable();g.setColor(color);g.setCornerRadius(dp(14));return g;
    }
    private void add(View v,int top){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);
        lp.topMargin=dp(top);body.addView(v,lp);
    }
    private TextView label(String s,int size,int color,int top){
        TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);
        t.setLineSpacing(dp(2),1);add(t,top);return t;
    }
    private Button button(String s,boolean primary,View.OnClickListener click){
        Button b=new Button(this);b.setText(s);b.setAllCaps(false);b.setTextSize(17);
        b.setMinHeight(dp(50));b.setTextColor(primary?BG:LIGHT);
        b.setBackground(bg(primary?ACCENT:CARD));b.setOnClickListener(click);add(b,10);return b;
    }
    @Override protected void onCreate(Bundle state){
        super.onCreate(state);
        ScrollView sc=new ScrollView(this);sc.setBackgroundColor(BG);sc.setFillViewport(true);
        sc.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());return i;
        });
        body=new LinearLayout(this);body.setOrientation(LinearLayout.VERTICAL);body.setPadding(dp(22),dp(24),dp(22),dp(32));
        sc.addView(body);setContentView(sc);
        label("N A M A K    /    O F F L I N E    /    2.5.0",12,ACCENT,0).setTypeface(Typeface.MONOSPACE);
        label("NamakASR Live",32,LIGHT,10).setTypeface(Typeface.DEFAULT_BOLD);
        label("English dictation on this device. Words can change until a pause.",16,MUTED,4);
        mic=button("Start dictation",true,v->{
            if(streaming){stop();return;}
            if(checkSelfPermission(MIC)!=PackageManager.PERMISSION_GRANTED)requestPermissions(new String[]{MIC},3);
            else start(true);
        });
        status=label("Ready",14,ACCENT,16);
        result=label("",18,LIGHT,7);result.setTextIsSelectable(true);
        save=button("Save transcript",false,v->startActivityForResult(
            new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
             .setType("text/plain").putExtra(Intent.EXTRA_TITLE,"transcript.txt"),2));
        save.setVisibility(View.GONE);
        demo=button("Live sample",false,v->start(false));
        choose=button("Choose audio",false,v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
            .setType("*/*").putExtra(Intent.EXTRA_MIME_TYPES,new String[]{"audio/*","video/*"}).addCategory(Intent.CATEGORY_OPENABLE),1));
        go=button("Transcribe sample",false,v->transcribe());
        label("Files     audio and video supported by device codecs",13,MUTED,12);
    }
    private void stop(){
        if(streaming){stopped=true;mic.setEnabled(false);status.setText("Finishing…");}
    }
    @Override protected void onPause(){stop();super.onPause();}
    @Override public void onRequestPermissionsResult(int code,String[] names,int[] grants){
        super.onRequestPermissionsResult(code,names,grants);
        if(code!=3)return;
        if(grants.length>0 && grants[0]==PackageManager.PERMISSION_GRANTED)start(true);
        else status.setText("Allow microphone access in Settings or use Live sample.");
    }
    private void busy(boolean liveMode){
        stopped=false;streaming=liveMode;mic.setEnabled(liveMode);
        mic.setText(liveMode?"Stop":"Start dictation");
        choose.setEnabled(false);go.setEnabled(false);demo.setEnabled(false);
        status.setText("Preparing model…");result.setText("");save.setVisibility(View.GONE);
    }
    private void finishText(String message,String text){
        runOnUiThread(()->{
            if(isDestroyed())return;
            streaming=false;mic.setEnabled(true);mic.setText("Start dictation");
            choose.setEnabled(true);go.setEnabled(true);demo.setEnabled(true);
            status.setText(message);result.setText(text);
            save.setVisibility(text.isEmpty()?View.GONE:View.VISIBLE);
        });
    }
    private void copy(InputStream stream,OutputStream target)throws IOException{
        try(InputStream in=stream;OutputStream out=target){
            if(in==null||out==null)throw new IOException("File unavailable");
            byte[] buf=new byte[65536];int n,total=0;
            while((n=in.read(buf))!=-1){
                total+=n;if(total>268435456)throw new IOException("Choose a file under 256 MiB.");
                out.write(buf,0,n);
            }
        }
    }
    private File model()throws IOException{
        String name="namakasr-65m-v2.q4";
        File file=new File(getFilesDir(),name);
        if(!file.exists()){
            File temp=new File(getFilesDir(),name+".tmp");
            copy(getAssets().open(name),new FileOutputStream(temp));
            if(!temp.renameTo(file))throw new IOException("Could not install model");
        }
        return file;
    }
    private void transcribe(){
        Uri selected=input;busy(false);
        WORKER.execute(()->{
            File src=new File(getCacheDir(),"input"),normalized=new File(getCacheDir(),"normalized.wav"),dest=new File(getCacheDir(),"transcript.txt");
            try{
                dest.delete();
                copy(selected==null?getAssets().open("train.wav"):getContentResolver().openInputStream(selected),new FileOutputStream(src));
                if(selected!=null)MediaInput.normalize(src,normalized);
                String err=runNative(model().getPath(),(selected==null?src:normalized).getPath(),dest.getPath(),"");
                if(!err.isEmpty())throw new IOException(err);
                String text=new String(Files.readAllBytes(dest.toPath()),StandardCharsets.UTF_8).trim();
                finishText(text.isEmpty()?"No speech detected":"Complete",text);
            }catch(Exception e){finishText("Try again. "+e.getMessage(),"");}
            finally{src.delete();normalized.delete();dest.delete();}
        });
    }
    private final class Session {
        final StringBuilder committed=new StringBuilder();
        final long start=SystemClock.elapsedRealtime();
        long first,seen;
        volatile long onset=-1;
        void submit(short[] pcm,boolean preview)throws IOException{
            if(pcm!=null){
                if(onset<0){
                    int sum=0;
                    for(short v:pcm)sum+=Math.abs((int)v);
                    if(sum>=320*120)onset=seen;
                }
                seen+=20;
            }
            String event=feedLive(pcm,preview);
            if(event==null)return;
            String text=event.substring(1);
            if(event.charAt(0)=='E')throw new IOException(text);
            boolean done=event.charAt(0)=='F';
            if(done&&!text.isEmpty()){
                if(committed.length()>0)committed.append(' ');
                committed.append(text);
            }
            String line=done?committed.toString():(committed.length()==0?text:committed+" "+text);
            long begin=start;
            runOnUiThread(()->{
                if(isDestroyed())return;
                result.setText(line);
                if(!done&&!text.isEmpty()&&first==0){
                    first=SystemClock.elapsedRealtime()-begin;
                    android.util.Log.i("NamakLive","First partial ms "+first+" from activity ms "+(onset<0?-1:first-onset));
                    status.setText("Live   ·   First words in "+first+" ms");
                }
            });
        }
    }
    private void start(boolean capture){
        busy(true);
        WORKER.execute(()->{
            Session session=null;
            try{
                String err=beginLive(model().getPath());
                if(!err.isEmpty())throw new IOException(err);
                if(stopped){finishText("Stopped","");return;}
                if(capture)session=record();
                else{
                    runOnUiThread(()->status.setText("Transcribing the live sample…"));
                    try(InputStream file=getAssets().open("train.wav")){
                        DataInputStream in=new DataInputStream(file);in.readFully(new byte[44]);
                        session=new Session();
                        byte[] b=new byte[640];
                        long due=session.start;
                        while(!stopped){
                            int n=0,m;
                            while(n<640&&(m=in.read(b,n,640-n))>0)n+=m;
                            if(n==0)break;
                            short[] frame=new short[320];
                            for(int i=0;i<n/2;i++)frame[i]=(short)((b[2*i]&255)|(b[2*i+1]<<8));
                            due+=20;SystemClock.sleep(Math.max(0,due-SystemClock.elapsedRealtime()));
                            session.submit(frame,true);
                        }
                    }
                }
                session.submit(null,true);
                String text=session.committed.toString();
                finishText(text.isEmpty()?"Stopped · No speech detected":"Live complete",text);
            }catch(Exception e){finishText("Stopped. "+e.getMessage(),session==null?"":session.committed.toString());}
        });
    }
    private Session record()throws Exception{
        int channel=AudioFormat.CHANNEL_IN_MONO,format=AudioFormat.ENCODING_PCM_16BIT;
        int min=AudioRecord.getMinBufferSize(16000,channel,format);
        if(min<=0)throw new IOException("16 kHz microphone unavailable");
        AudioRecord recorder=new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
            16000,channel,format,Math.max(16000,2*min));
        try{
            recorder.startRecording();
            if(recorder.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING)throw new IOException("Microphone unavailable");
            Session s=new Session();
            runOnUiThread(()->status.setText("Listening on this device…"));
            ArrayBlockingQueue<short[]> queue=new ArrayBlockingQueue<>(400);
            Thread reader=new Thread(()->{
                try{
                    while(!stopped){
                        short[] frame=new short[320];int n=0;
                        while(n<320&&!stopped){
                            int got=recorder.read(frame,n,320-n,AudioRecord.READ_BLOCKING);
                            if(got<=0)return;
                            n+=got;
                        }
                        if(n>0&&!queue.offer(frame))return;
                    }
                }finally{if(!stopped)android.util.Log.w("NamakLive","Capture interrupted");}
            },"Microphone");
            reader.start();
            try{
                while(reader.isAlive()||!queue.isEmpty()){
                    short[] data=queue.poll(80,TimeUnit.MILLISECONDS);
                    if(data!=null)s.submit(data,queue.isEmpty());
                }
                if(!stopped)throw new IOException("Capture interrupted or device too slow");
            }finally{stopped=true;recorder.stop();reader.join(500);}
            return s;
        }finally{recorder.release();}
    }
    @Override protected void onActivityResult(int request,int code,Intent data){
        super.onActivityResult(request,code,data);
        if(code!=RESULT_OK||data==null||data.getData()==null)return;
        if(request==1){
            input=data.getData();go.setText("Transcribe selected audio");status.setText("Audio selected");
            result.setText("");save.setVisibility(View.GONE);
        }else if(request==2){
            byte[] text=(result.getText()+"\n").getBytes(StandardCharsets.UTF_8);
            WORKER.execute(()->{
                try(OutputStream out=getContentResolver().openOutputStream(data.getData())){
                    out.write(text);runOnUiThread(()->status.setText("File saved"));
                }catch(Exception e){runOnUiThread(()->status.setText("Could not save file"));}
            });
        }
    }
}

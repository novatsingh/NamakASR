// Optional FFmpeg decoder for local files. The canonical WAV and MPEG-1 MP3
// paths never launch a subprocess. Decode in bounded chunks into a temporary
// seekable PCM file. No shell, network protocols, playlists or video decoding.
#if !defined(__ANDROID__) && !defined(__wasm__)
#define MEDIA_FORMATS "aac,ac3,aiff,amr,ape,asf,au,avi,eac3,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav,wv"
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
#include <signal.h>
#include <errno.h>
extern char **environ;
#endif

// A local file protocol prefix also prevents a filename starting with '-' from
// being interpreted as an option. The caller already opened and sized the file.
static FILE *decode_media(const char *path,int *samples){
    size_t size=strlen(path);
    if(size>32760)return NULL;
    char *input=malloc(size+6);
    if(!input)return NULL;
    memcpy(input,"file:",5);memcpy(input+5,path,size+1);
    FILE *out=tmpfile();
    if(!out){free(input);return NULL;}
    unsigned char block[65536];
    size_t total=0;
    int ok=1;
#ifdef _WIN32
    // Quote the path according to the Windows argument parser, including
    // backslashes preceding the closing quote. No command interpreter is used.
    const char *prefix="ffmpeg.exe -nostdin -hide_banner -v error -xerror -protocol_whitelist file,pipe -format_whitelist " MEDIA_FORMATS " -i ";
    const char *suffix=" -map 0:a:0 -vn -sn -dn -t 3600.01 -ac 1 -ar 16000 -f s16le pipe:1";
    char *cmd=malloc(strlen(prefix)+2*strlen(input)+strlen(suffix)+4);
    if(!cmd){fclose(out);free(input);return NULL;}
    char *p=cmd;memcpy(p,prefix,strlen(prefix));p+=strlen(prefix);*p++='"';
    size_t slashes=0;
    for(const char *q=input;;q++){
        if(*q=='\\'){slashes++;continue;}
        size_t count=(*q=='"'||!*q)?2*slashes+(*q=='"'):slashes;
        while(count--)*p++='\\';
        slashes=0;
        if(!*q)break;
        *p++=*q;
    }
    *p++='"';strcpy(p,suffix);
    SECURITY_ATTRIBUTES sa={sizeof sa,NULL,TRUE};
    HANDLE r=NULL,w=NULL;
    if(!CreatePipe(&r,&w,&sa,0)||!SetHandleInformation(r,HANDLE_FLAG_INHERIT,0)){
        if(r)CloseHandle(r);if(w)CloseHandle(w);free(cmd);free(input);fclose(out);return NULL;
    }
    STARTUPINFOA si={0};si.cb=sizeof si;si.dwFlags=STARTF_USESTDHANDLES;
    si.hStdInput=GetStdHandle(STD_INPUT_HANDLE);si.hStdError=GetStdHandle(STD_ERROR_HANDLE);si.hStdOutput=w;
    PROCESS_INFORMATION pi={0};
    BOOL started=CreateProcessA(NULL,cmd,NULL,NULL,TRUE,CREATE_NO_WINDOW,NULL,NULL,&si,&pi);
    CloseHandle(w);free(cmd);
    if(!started){CloseHandle(r);fclose(out);free(input);return NULL;}
    for(;;){
        DWORD n=0;
        if(!ReadFile(r,block,sizeof block,&n,NULL)){
            if(GetLastError()!=ERROR_BROKEN_PIPE)ok=0;
            break;
        }
        if(!n)break;
        total+=n;
        if(total>(size_t)MAXS*2||fwrite(block,1,n,out)!=n){ok=0;break;}
    }
    CloseHandle(r);
    if(!ok)TerminateProcess(pi.hProcess,1);
    WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD status=1;GetExitCodeProcess(pi.hProcess,&status);
    CloseHandle(pi.hThread);CloseHandle(pi.hProcess);
    ok=ok&&status==0;
#else
    int fd[2];
    if(pipe(fd)){fclose(out);free(input);return NULL;}
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions)){
        close(fd[0]);close(fd[1]);fclose(out);free(input);return NULL;
    }
    int error=posix_spawn_file_actions_addclose(&actions,fd[0]);
    if(!error)error=posix_spawn_file_actions_adddup2(&actions,fd[1],STDOUT_FILENO);
    if(!error)error=posix_spawn_file_actions_addclose(&actions,fd[1]);
    char *argv[]={"ffmpeg","-nostdin","-hide_banner","-v","error","-xerror",
        "-protocol_whitelist","file,pipe","-format_whitelist",MEDIA_FORMATS,
        "-i",input,"-map","0:a:0","-vn","-sn","-dn","-t","3600.01","-ac","1","-ar","16000","-f","s16le","pipe:1",NULL};
    pid_t pid;
    if(!error)error=posix_spawnp(&pid,"ffmpeg",&actions,NULL,argv,environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fd[1]);
    if(error){close(fd[0]);fclose(out);free(input);return NULL;}
    for(;;){
        ssize_t n=read(fd[0],block,sizeof block);
        if(n<0&&errno==EINTR)continue;
        if(n<0){ok=0;break;}
        if(!n)break;
        total+=(size_t)n;
        if(total>(size_t)MAXS*2||fwrite(block,1,(size_t)n,out)!=(size_t)n){ok=0;break;}
    }
    close(fd[0]);
    if(!ok)kill(pid,SIGKILL);
    int status;pid_t waited;
    do{waited=waitpid(pid,&status,0);}while(waited<0&&errno==EINTR);
    ok=ok&&waited==pid&&WIFEXITED(status)&&WEXITSTATUS(status)==0;
#endif
    free(input);
    if(!ok||!total||total%2||fflush(out)||fseek(out,0,SEEK_SET)){fclose(out);return NULL;}
    *samples=(int)(total/2);
    return out;
}
#undef MEDIA_FORMATS
#endif

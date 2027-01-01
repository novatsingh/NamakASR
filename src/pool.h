// Persistent team. One foreground caller, three workers, condition variables at rest.
#ifdef _WIN32
#include <windows.h>
typedef CRITICAL_SECTION Mutex;
typedef CONDITION_VARIABLE Cond;
#define LOCK EnterCriticalSection(&mu)
#define UNLOCK LeaveCriticalSection(&mu)
#define SIGNAL(q) WakeAllConditionVariable(&q)
#define WAIT(q) SleepConditionVariableCS(&q,&mu,INFINITE)
static Mutex mu;static Cond go,done;
#define WORKER DWORD WINAPI
#else
#include <pthread.h>
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go=PTHREAD_COND_INITIALIZER,done=PTHREAD_COND_INITIALIZER;
#define LOCK pthread_mutex_lock(&mu)
#define UNLOCK pthread_mutex_unlock(&mu)
#define SIGNAL(q) pthread_cond_broadcast(&q)
#define WAIT(q) pthread_cond_wait(&q,&mu)
#define WORKER void *
#endif
typedef void (*Task)(void*,int,int);
static Task operation;
static int members=1,phase,remaining,tasks;
static void *context;
static WORKER worker(void *arg){
 int id=(int)(intptr_t)arg,last=0;LOCK;
 for(;;){while(last==phase)WAIT(go);last=phase;
 int start=tasks*id/members,end=tasks*(id+1)/members;
 UNLOCK;operation(context,start,end);LOCK;
 if(!--remaining)SIGNAL(done);}
 return 0;
}
static void pool_init(void){
#ifdef _WIN32
 InitializeCriticalSection(&mu);InitializeConditionVariable(&go);InitializeConditionVariable(&done);
#endif
 for(int id=1;id<4;id++){
#ifdef _WIN32
 HANDLE th=CreateThread(NULL,0,worker,(void*)(intptr_t)id,0,NULL);if(!th)break;CloseHandle(th);
#else
 pthread_t th;if(pthread_create(&th,NULL,worker,(void*)(intptr_t)id))break;pthread_detach(th);
#endif
 members++;
 }
}
static void team(Task fn,void *ctx,int n,int multi){
 if(!multi||members==1||n<2){fn(ctx,0,n);return;}
 LOCK;tasks=n;operation=fn;context=ctx;remaining=members-1;++phase;SIGNAL(go);UNLOCK;
 fn(ctx,0,n/members);LOCK;while(remaining)WAIT(done);UNLOCK;
}

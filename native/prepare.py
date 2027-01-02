"""Use the same model layout, operators and search as the main engine."""
from pathlib import Path
import sys
src=Path(__file__).resolve().parent.parent/'src'
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
def get(name):return (src/(name+'.h')).read_text()
def emit(name,text):(out/(name+'.inc')).write_text(text)
s=get('cpu')
s=s[s.index('static void compute'):]
i=s.index('   __m256 b[16]'); j=s.index('   for(int j=0;j<n;j++)d[j]=sw',i)
emit('rows',s[:i]+'''   memcpy(d,r,n*sizeof(float));
   for(int m=0;m<9;m++){
    int u=f+m%3;if(u<0||u>=Fin)continue;
    const float*in=x+((v+m/3)*Fin+u)*c;
    for(int p=0;p<c;p++){
     const float *w=z+(m*c+p)*n;
     for(int j=0;j<n;j++)d[j]+=in[p]*w[j];
    }
   }
'''+s[j:])
s=get('compact')
emit('compact',s[:s.index('#ifndef _WIN32')]+s[s.index('  compute(&j'):])
s=get('encoder')
# Short previews may pad to 600 ms. Final decoding still uses the original one-second floor.
s=s.replace('frames<100','frames<60')
s=s[:s.index('#if !defined(USE_CUDA)')]+'''
#include "projection.h"
static void run(Job a){
 a.model=model;
 if(a.op==LINEAR){w4_resolve(&a);project(&a);}
 else compute(&a,0,a.rows);
}
'''+s[s.index('static void linear(Mat'):]
s=s.replace('"compact.h"','"compact.inc"')
s=s[:s.index(' #if defined(__GNUC__)')]+s[s.index('#endif\n arena_init();'):]
emit('encoder',s.replace('_mm_malloc(NAMAK_ARENA*sizeof(float),64)','malloc(NAMAK_ARENA*sizeof(float))').replace('_mm_free','free'))
s=get('decoder').replace('#include "joiner.h"','')
emit('decoder',s)
s=get('runner')
emit('boundary',s[s.index('static int boundary'):s.index('// Estimate relative')])

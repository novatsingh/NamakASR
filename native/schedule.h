// Generated from src/live.namak by Namak 0.31.0.
#include <stdbool.h>
static U fn_live_tick(U local1, U local2, U local3, U local4) {
    U v0=local1;
    U v1=local2;
    U v2=local3;
    U v3=local4;
    U v4=UINT64_C(12);
    U v5=UINT64_C(99);
    bool v6=v0>v5;
    U v7=UINT64_C(24);
    U v8=v6?v7:v4;
    U v9=UINT64_C(249);
    bool v10=v0>v9;
    U v11=UINT64_C(49);
    U v12=v10?v11:v8;
    U v13=UINT64_C(499);
    bool v14=v0>v13;
    U v15=UINT64_C(79);
    U v16=v14?v15:v12;
    U v17=UINT64_C(1);
    bool v18=v3==v17;
    U v19=v18?v4:v16;
    U v20=UINT64_C(0);
    bool v21=v1>v19;
    U v22=v21?v17:v20;
    bool v23=v2>v7;
    bool v24=v0>v11;
    bool v25=v23&&v24;
    U v26=UINT64_C(2);
    U v27=v25?v26:v22;
    U v28=UINT64_C(799);
    bool v29=v0>v28;
    U v30=v29?v26:v27;
    return v30;
}

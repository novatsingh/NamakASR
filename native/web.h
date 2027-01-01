// The worker verifies the model SHA-256 before copying into this module.
static short web_input[BLOCK];
#define EXPORT(name) __attribute__((export_name(#name)))
EXPORT(allocate) unsigned char *allocate(void){return weights=mem(model_bytes);}
EXPORT(ready) short *ready(void){
    init_lut();fbank_init();init_encoder();live_reset();return web_input;
}
EXPORT(reset) void reset(void){live_reset();}
EXPORT(push) int push(int mode){return live_feed(mode?web_input:NULL,mode==1);}
EXPORT(transcript) char *transcript(void){return live.text;}
EXPORT(end_ms) int end_ms(void){return (int)live.end;}

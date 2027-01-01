// The batch client sends the entire request before reading ordered replies.
// Jobs share one immutable model. Never concatenate utterances for inference.
static void batch_reply(const char *text){
 uint32_t n=text?(uint32_t)strlen(text):0;
 if(fwrite(&n,4,1,stdout)!=1||(n&&fwrite(text,1,n,stdout)!=n))fail("Batch output");
}
static void batch(void){
 fwrite("NB23",1,4,stdout);fflush(stdout);
 for(;;){
  uint32_t k;
  size_t got=fread(&k,1,4,stdin);
  if(!got&&feof(stdin))return;
  if(got!=4||!k||k>64)fail("Invalid batch size");
  Part parts[64];int used=0;
  uint32_t lengths[64];
  if(fread(lengths,4,k,stdin)!=k)fail("Missing sample lengths");
  for(int i=0;i<k;i++){
   if(!lengths[i]||lengths[i]>288000)fail("Batch clips must be at most 18s");
   parts[i]=(Part){used,(int)lengths[i],i};used+=lengths[i];
  }
  short *raw=mem((size_t)used*2);
  if(fread(raw,2,used,stdin)!=(size_t)used)fail("Incomplete PCM data");
  qsort(parts,k,sizeof(Part),longer);
  sentences=mem(k*sizeof(char*));
  submit(raw,parts,k);
  for(int i=0;i<k;i++){batch_reply(sentences[i]);free(sentences[i]);}
  free(sentences);sentences=NULL;free(raw);
  if(fflush(stdout))fail("Batch output");
 }
}

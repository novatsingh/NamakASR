"""Check the published counts and timings against the shipped binaries, offline."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1]
docs=root/'docs'
read=lambda name: json.loads((docs/(name+'.json')).read_text())
serial=[read('full22'),read('full23')]
bulk=read('parallel23')
perf=read('speed23')
assert bulk['clips']==2620 and bulk['workers']==9 and bulk['threads_per_worker']==1
assert serial[0]['corpus_sha256']==serial[1]['corpus_sha256']==bulk['corpus_sha256']
assert serial[0]['cpu']==serial[1]['cpu']==perf['cpu']
assert serial[0]['affinity']==serial[1]['affinity']==bulk['affinity']==perf['allowed_processors']
assert serial[0]['model_sha256']==serial[1]['model_sha256']==bulk['model_sha256']==perf['model_sha256']
assert serial[0]['engine_sha256']=='46fb6d41a0db02e66a15e56a9a4dc3d23521bb1e3cd0f973ace5208ca93c7db6'
assert serial[1]['engine_sha256']=='4574f709d0f1c5dfcec08becbb32bb638a1048d28fe0adc7318803016d51c935'
assert serial[0]['output_sha256']!=serial[1]['output_sha256']
assert set(perf['results'])=={'baseline22','namakssr-engine'}
for run,batch in zip(serial,bulk['results'],strict=True):
    name=run['engine']
    assert batch['engine']==name
    assert hashlib.sha256((root/'bin'/name).read_bytes()).hexdigest()==run['engine_sha256']
    assert perf['executables'][name]==batch['engine_sha256']==run['engine_sha256']
    total=run['totals']
    assert batch['output_sha256']==run['output_sha256']
    assert batch['edits']==total['edits'] and batch['wer_percent']==total['wer_percent']
    assert (total['clips'],total['words'],len(run['speakers']))==(2620,53027,40)
    assert total['samples']/16000==bulk['seconds']==total['audio_seconds']
    assert math.isclose(total['speed_x'],bulk['seconds']/total['request_seconds'])
    assert math.isclose(batch['speed_x'],bulk['seconds']/batch['elapsed_s'])
    assert batch['words']==53027 and round(100*batch['edits']/53027,4)==batch['wer_percent']
    for field in ('samples','insert','delete','replace','edits','clips','words'):
        assert sum(row[field] for row in run['speakers'].values())==total[field]
    for row in [total,*run['speakers'].values()]:
        assert row['insert']+row['delete']+row['replace']==row['edits']
        assert round(row['edits']*100/row['words'],4)==row['wer_percent']
    timing=perf['results'][name]
    assert len(timing['rounds'])==6
    wall=median(sum(f['seconds'] for f in item['files'].values()) for item in timing['rounds'])
    assert math.isclose(perf['timed_audio_s']/wall,timing['speed'])
    samples=timing['warm']['requests_ms']
    assert len(samples)==160 and median(samples)==timing['warm']['median_ms']
    assert sorted(samples)[151]==timing['warm']['p95_ms']
    print(name,total['wer_percent'],timing['speed'],median(samples))

rerun = read('file-check-2.4.2')
for key in ('engine_sha256', 'model_sha256', 'corpus_sha256', 'output_sha256', 'speakers'):
    if rerun[key] != serial[1][key]:
        raise ValueError('2.4.2 file regression mismatch in ' + key)
for key in ('clips', 'samples', 'words', 'insert', 'delete', 'replace', 'edits', 'wer_percent'):
    if rerun['totals'][key] != serial[1]['totals'][key]:
        raise ValueError('2.4.2 file total mismatch in ' + key)
print('2.4.2 file regression matched all 2,620 transcripts by aggregate digest')

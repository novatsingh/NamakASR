"""Run the packaged APK via the same visible controls a user taps."""
import re, subprocess as sp, time, xml.etree.ElementTree as ET
from pathlib import Path
def adb(*args):
    return sp.check_output(['adb',*map(str,args)])
tts=Path('namaktts.py').exists()
pkg='org.namak.'+('namaktts' if tts else 'namakssr')
apk=next(Path('dist').glob('*.apk'))
print(adb('install','-r',apk))
adb('shell','am','start','-W','-n',pkg+'.v23/'+pkg+'.MainActivity')
def wait(label,tap=False):
    deadline=time.monotonic()+110
    tree=''
    waited=False
    while time.monotonic()<deadline:
        try:
            adb('shell','uiautomator','dump','/sdcard/window.xml')
            tree=adb('exec-out','cat','/sdcard/window.xml').decode()
            xml=ET.fromstring(tree)
            if not waited and "Pixel Launcher isn't responding" in tree:
                for node in xml.iter('node'):
                    if node.get('text')=='Wait' and node.get('package')=='android':
                        x,y,r,b=map(int,re.findall('[0-9]+',node.get('bounds')))
                        adb('shell','input','tap',(x+r)//2,(b+y)//2)
                        waited=True
                        break
                time.sleep(1)
                continue
            for node in xml.iter('node'):
                if label in node.get('text','') and node.get('enabled')=='true':
                    if tap:
                        x,y,r,b=map(int,re.findall('[0-9]+',node.get('bounds')))
                        adb('shell','input','tap',(r+x)//2,(b+y)//2)
                    print('Verified',label,flush=True)
                    return
        except (sp.CalledProcessError,ET.ParseError):pass
        time.sleep(1)
    print(tree[-3500:])
    raise RuntimeError('UI did not show '+label)
try:
    wait('Generate speech' if tts else 'Transcribe sample',True)
    wait('4.6 seconds' if tts else Path('examples/train.txt').read_text().strip())
    if tts:wait('Play speech',True)
    wait('Save WAV' if tts else 'Save transcript')
    Path('preview.png').write_bytes(adb('exec-out','screencap','-p'))
finally:
    print(adb('logcat','-b','crash','-d').decode()[-2500:])

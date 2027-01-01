"""Run the packaged APK via the same visible controls a user taps."""
import re, subprocess as sp, time, xml.etree.ElementTree as ET
from pathlib import Path
def adb(*args):
    return sp.check_output(['adb',*map(str,args)])
pkg='org.namak.namakasr'
apk=next(Path('dist').glob('*.apk'))
print(adb('install','-r',apk))
version = Path("VERSION").read_text().strip()
assert "versionName=" + version in adb("shell", "dumpsys", "package", pkg + ".v24").decode()
adb('shell','am','start','-W','-n',pkg+'.v24/'+pkg+'.MainActivity')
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
                if node.get('package')==pkg+'.v24' and label in node.get('text','') and node.get('enabled')=='true':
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
    wait('Transcribe sample',True)
    wait(Path('examples/train.txt').read_text().strip())
    wait('Save transcript')
    adb('logcat','-c')
    wait('Live sample',True)
    wait('Live complete')
    wait(Path('examples/train.txt').read_text().strip())
    log=adb('logcat','-d','-s','NamakLive:I').decode()
    print(log,flush=True)
    assert 'First partial ms' in log
    Path('preview.png').write_bytes(adb('exec-out','screencap','-p'))
    adb('shell','pm','grant',pkg+'.v24','android.permission.RECORD_AUDIO')
    wait('Start dictation',True)
    wait('Listening on this device')
    wait('Stop',True)
    wait('Start dictation')
finally:
    print(adb('logcat','-b','crash','-d').decode()[-2500:])

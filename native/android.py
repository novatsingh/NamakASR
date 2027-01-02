from pathlib import Path
import os,subprocess as sp,shutil as sh, secrets, zipfile
def package(title,ver,build,dist,packdata,compile_app):
    sdk=Path(os.environ['ANDROID_HOME'])
    version='35.0.0'
    tools=sdk/'build-tools'/version
    jar=sdk/'platforms/android-35/android.jar'
    ndk=Path(os.environ['ANDROID_NDK_HOME'])
    def run(*a,**kw):sp.run(list(map(str,a)),check=True,**kw)
    for arch,triple in [('arm64-v8a','aarch64'),('x86_64','x86_64')]:
        lib=build/'lib'/arch
        lib.mkdir(exist_ok=True,parents=True)
        cc=ndk/f'toolchains/llvm/prebuilt/linux-x86_64/bin/{triple}-linux-android26-clang'
        compile_app(cc,arch,lib/'libspeech.so',['-shared','-fPIC','-Wl,-z,max-page-size=16384','-Wl,--no-undefined','-fvisibility=hidden','-Wl,-s'])
    packdata(build/'assets')
    activity='org.namak.'+title.lower()+'.MainActivity'
    package_id='org.namak.'+title.lower()+'.v24'
    major, minor, patch = map(int, ver.split("."))
    code = major * 1000000 + minor * 1000 + patch
    manifest=build/'AndroidManifest.xml'
    manifest.write_text(f'''<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="{package_id}" android:versionCode="{code}" android:versionName="{ver}">
    <uses-sdk android:minSdkVersion="26" android:targetSdkVersion="35"/>
    <uses-permission android:name="android.permission.RECORD_AUDIO"/>
    <application android:label="{title} Live" android:allowBackup="false" android:theme="@android:style/Theme.Material.NoActionBar" android:icon="@drawable/icon" android:extractNativeLibs="true">
        <activity android:name="{activity}" android:exported="true" android:windowSoftInputMode="adjustResize" android:configChanges="orientation|screenSize|keyboardHidden">
            <intent-filter>
                <action android:name="android.intent.action.MAIN"/>
                <category android:name="android.intent.category.LAUNCHER"/>
            </intent-filter>
        </activity>
    </application>
</manifest>''')
    classes=build/'classes'
    classes.mkdir(exist_ok=True)
    run('javac','--release','11','-classpath',jar,'-d',classes,'native/MainActivity.java','native/MediaInput.java')
    run(tools/'d8','--lib',jar,'--min-api','26','--output',build,*classes.rglob('*.class'))
    run(tools/'aapt2','compile','--dir','native/res','-o',build/'resources.zip')
    # AAPT2 stores mildly compressible weights verbatim. Append all assets
    # with explicit DEFLATE before zipalign and signing. AssetManager streams
    # them into app storage, so they need no direct file descriptor.
    run(tools/'aapt2','link','-I',jar,'--manifest',manifest,'-o',build/'app.apk',build/'resources.zip')
    with zipfile.ZipFile(build/'app.apk','a',zipfile.ZIP_DEFLATED) as apk:
        for f in [build/'classes.dex',*build.glob('lib/*/*.so'),*sorted((build/'assets').glob('*'))]:
            if f.is_file():apk.write(f,f.relative_to(build))
    run(tools/'zipalign','-f','-p','4',build/'app.apk',build/'aligned.apk')
    # Ephemeral testing certificate. Never store signing keys in artifacts or source.
    import tempfile
    with tempfile.TemporaryDirectory() as keydir:
        key=Path(keydir)/'preview.jks'
        env=dict(os.environ,PREVIEW_PASS=secrets.token_urlsafe(32))
        run('keytool','-genkeypair','-keystore',key,'-keyalg','RSA','-keysize','2048','-validity','3650','-alias','preview','-dname',f'CN={title} preview','-storepass:env','PREVIEW_PASS','-keypass:env','PREVIEW_PASS',env=env)
        apk=dist/f'{title}-{ver}-Android.apk'
        run(tools/'apksigner','sign','--ks',key,'--ks-pass','env:PREVIEW_PASS','--out',apk,build/'aligned.apk',env=env)
        run(tools/'apksigner','verify','--verbose',apk)
        with zipfile.ZipFile(apk) as archive:
            if archive.testzip() is not None:raise ValueError('Corrupt APK member')
            if archive.read('assets/namakasr-65m-v2.q4')!=(build/'assets/namakasr-65m-v2.q4').read_bytes():
                raise ValueError('Packaged checkpoint differs from the verified image')
        if apk.stat().st_size>=40_000_000:raise ValueError('APK exceeds the 40 MB limit')

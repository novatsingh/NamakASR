# NamakASR live example

[Play the English announcement](train.wav) · [Expected text](train.txt) · [Try it in Namak Lab](https://novatsingh.github.io/Namak/#listen)

On Linux, run these commands from the project root after setting up the model.

```sh
./namakasr --demo
./namakasr --live examples/train.wav
```

The second command prints draft revisions and final phrases. Replace the current draft each time. Append a phrase to your transcript only when its event says `"final": true`. The file test runs as fast as the CPU allows. Choose **Live sample** in Namak Lab to hear the recording at normal speed.

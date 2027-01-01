#!/bin/bash
set -euo pipefail
script=$(realpath "$0")
if [[ ! -d LibriSpeech/test-clean ]];then
 curl -fL --retry 3 -o test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
 tar -xzf test-clean.tar.gz --wildcards 'LibriSpeech/test-clean/1284/*' 'LibriSpeech/test-clean/1995/*' 'LibriSpeech/test-clean/260/*' 'LibriSpeech/test-clean/1320/*' 'LibriSpeech/test-clean/2094/*'
fi
curl -fL --retry 3 -o jfk.wav https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav
python3 "$(dirname "$script")/audio.py"

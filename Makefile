.PHONY: setup test demo rebuild
setup:
	chmod +x namakasr namakssr bin/namak*
	python3 model.py --compact
test:
	chmod +x namakasr namakssr bin/namak*
	python3 test.py
	python3 test23.py
	python3 native/test_schedule.py
demo:
	./namakasr --demo
rebuild:
	bash build.sh

.PHONY: compact
compact:
	python3 model.py
	OPENBLAS_NUM_THREADS=1 python3 tools/pack25.py models/namakssr-65m.q8 models/namakasr-65m.q4 --stats tools/data/dev-clean-activation-moments.bin.gz
	python3 tools/pack26.py models/namakasr-65m.q4 models/namakasr-65m-v2.q4
	python3 model.py --compact --check

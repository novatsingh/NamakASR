.PHONY: setup test demo rebuild
setup:
	chmod +x namakasr namakssr bin/*
	python3 model.py
test:
	chmod +x namakasr namakssr bin/*
	python3 test.py
	python3 test23.py
demo:
	./namakasr --demo
rebuild:
	bash build.sh

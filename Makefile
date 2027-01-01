.PHONY: setup test demo rebuild
setup:
	chmod +x namakssr bin/*
	python3 model.py
test:
	chmod +x namakssr bin/*
	python3 test.py
	python3 test23.py
demo:
	./namakssr --demo
rebuild:
	bash build.sh

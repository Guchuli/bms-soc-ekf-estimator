.PHONY: demo test c-build c-test clean all

demo:
	python run_demo.py

test:
	pytest -q

c-build:
	cmake -S c -B c/build -DCMAKE_BUILD_TYPE=Release
	cmake --build c/build

c-test: c-build
	ctest --test-dir c/build --output-on-failure

all: demo test c-test

clean:
	rm -rf c/build .pytest_cache src/bms_soc/__pycache__ tests/__pycache__

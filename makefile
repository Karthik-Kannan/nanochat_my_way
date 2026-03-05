.PHONY: dev clean clean-all

dev:
	(command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh) && \
	export PATH="$$HOME/.local/bin:$$PATH" && \
	uv venv venv && \
	. venv/bin/activate && uv sync --active && \
	mkdir -p test_data

clean:
	rm -rf venv

make clean-all: clean
	rm -rf test_data

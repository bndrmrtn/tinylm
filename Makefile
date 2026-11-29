SIZE ?= 10000
PROMPT ?= hello

build:
	@go build -o bin/tinylm .

train: build
	@./bin/tinylm train $(SIZE)

prompt: build
	@./bin/tinylm $(PROMPT)

run: build
	@./bin/tinylm

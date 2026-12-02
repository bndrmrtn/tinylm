MODEL ?= tiny:v1
TEMPERATURE ?= 0.4
RESUME ?= 0

BIN := bin/tinylm

.PHONY: build train prompt inspect models run test

build:
	@mkdir -p bin
	@go build -o $(BIN) ./cmd/tinylm

train: build
	@$(BIN) train $(MODEL) $(if $(filter 1,$(RESUME)),--resume)

prompt: build
	@$(BIN) prompt --model=$(MODEL) --temperature=$(TEMPERATURE)

inspect: build
	@$(BIN) inspect --model=$(MODEL)

models: build
	@$(BIN) models

run: build
	@$(BIN)

test:
	@go test ./... -cover

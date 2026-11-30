build:
	@go build -o bin/tinylm ./cmd/tinylm

train: build
	@./bin/tinylm train

prompt: build
	@./bin/tinylm prompt

run: build
	@./bin/tinylm

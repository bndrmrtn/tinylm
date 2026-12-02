package storage

import (
	"encoding/gob"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type EpochMetrics struct {
	Epoch      int
	Loss       float64
	Perplexity float64
	Duration   time.Duration
}

type TrainingState struct {
	Epoch            int
	NextConversation int
	LossSum          float64
	TokenCount       int
	EpochDuration    time.Duration

	ConfigHash [32]byte
	DataHash   [32]byte

	History []EpochMetrics
}

type ModelCache struct {
	Model     *model.LanguageModel
	Tokenizer *tokenizer.BPETokenizer
	Training  *TrainingState
}

func WriteAtomic(path string, write func(io.Writer) error) error {
	dir := filepath.Dir(path)

	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}

	file, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}

	defer os.Remove(file.Name())
	defer file.Close()

	if err := write(file); err != nil {
		return err
	}

	if err := file.Sync(); err != nil {
		return err
	}

	if err := file.Close(); err != nil {
		return err
	}

	return os.Rename(file.Name(), path)
}

func SaveModel(path string, cache *ModelCache) error {
	return WriteAtomic(path, func(w io.Writer) error {
		return gob.NewEncoder(w).Encode(cache)
	})
}

func LoadModel(path string) (*ModelCache, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var cache ModelCache

	if err := gob.NewDecoder(file).Decode(&cache); err != nil {
		return nil, err
	}

	return &cache, nil
}

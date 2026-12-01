package storage

import (
	"encoding/gob"
	"os"
	"path/filepath"

	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type ModelCache struct {
	Model     *model.LanguageModel
	Tokenizer *tokenizer.BPETokenizer
}

func SaveModel(path string, cache *ModelCache) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	return gob.NewEncoder(file).Encode(cache)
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

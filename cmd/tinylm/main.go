package main

import (
	"log"
	"os"

	"github.com/bndrmrtn/tinylm/internal/dataset"
	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/storage"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

const (
	contextSize = 3
	hiddenSize  = 32
	epochs      = 100
	modelPath   = "bin/model.gob"
)

func main() {
	if len(os.Args) != 2 {
		log.Fatal("Usage: tinylm [train|prompt]")
	}

	switch os.Args[1] {
	case "train":
		dataset, err := dataset.LoadDataset("training.txt")
		if err != nil {
			log.Fatal(err)
		}

		tokenizer := tokenizer.NewTokenizer()
		dataset.Learn(tokenizer)

		model := model.NewLanguageModel(
			tokenizer.Size(),
			hiddenSize,
			contextSize,
		)

		train(dataset, tokenizer, model)

		err = storage.SaveModel(modelPath, &storage.ModelCache{
			Model:     model,
			Tokenizer: tokenizer,
		})
		if err != nil {
			log.Fatal(err)
		}

	case "prompt":
		cache, err := storage.LoadModel(modelPath)
		if err != nil {
			log.Fatal(err)
		}

		prompt(cache.Tokenizer, cache.Model)

	default:
		log.Fatal("Unknown mode")
	}
}

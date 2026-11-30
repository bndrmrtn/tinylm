package main

import (
	"fmt"
	"log"

	"github.com/bndrmrtn/tinylm/internal/dataset"
	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func train(dataset *dataset.Dataset, t *tokenizer.Tokenizer, model *model.LanguageModel) {
	if len(dataset.Conversations) == 0 {
		log.Fatal("Dataset is empty")
	}

	encoded := make([][]tokenizer.TokenID, len(dataset.Conversations))

	for i, conversation := range dataset.Conversations {
		encoded[i] = conversation.Encode(t)
	}

	for epoch := range epochs {
		var loss float64

		for _, ids := range encoded {
			loss += model.Train(ids, 0.01)
		}

		if (epoch+1)%10 == 0 {
			fmt.Printf(
				"Epoch: %d, Loss: %.6f\n",
				epoch+1,
				loss/float64(len(encoded)),
			)
		}
	}
}

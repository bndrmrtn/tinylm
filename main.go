package main

import (
	"fmt"
	"log"
)

func main() {
	dataset, err := LoadDataset("training.txt")
	if err != nil {
		log.Fatal(err)
	}

	tokenizer := NewTokenizer()
	dataset.Learn(tokenizer)

	model := NewLanguageModel(tokenizer.Size(), 32)

	for epoch := range 1000 {
		var loss float64

		for _, conversation := range dataset.Conversations {
			ids := conversation.Encode(tokenizer)
			loss += model.Train(ids, 0.01)
		}

		if epoch%100 == 0 {
			fmt.Println("Epoch:", epoch, "Loss:", loss/float64(len(dataset.Conversations)))
		}
	}

	result := model.GenerateSequence(TokenAssistant, 20)

	fmt.Println(tokenizer.Decode(result))
}

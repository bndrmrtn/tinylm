package main

import (
	"bufio"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func prompt(t *tokenizer.Tokenizer, model *model.LanguageModel) {
	scanner := bufio.NewScanner(os.Stdin)

	for {
		fmt.Print("Prompt: ")

		if !scanner.Scan() {
			break
		}

		text := strings.TrimSpace(scanner.Text())

		if text == "/exit" {
			break
		}

		if text == "" {
			continue
		}

		ids := []tokenizer.TokenID{tokenizer.TokenBOS, tokenizer.TokenUser}
		ids = append(ids, t.Encode(text)...)
		ids = append(ids, tokenizer.TokenAssistant)

		if len(ids) < model.ContextSize {
			fmt.Println("Prompt is too short")
			continue
		}

		result := model.GenerateSequence(ids, 20)

		fmt.Println(t.Decode(result))
	}

	if err := scanner.Err(); err != nil {
		log.Fatal(err)
	}
}

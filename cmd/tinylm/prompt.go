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
	history := []tokenizer.TokenID{tokenizer.TokenBOS}
	fmt.Println("Context size:", model.ContextSize)

	for {
		fmt.Print("User: ")

		if !scanner.Scan() {
			break
		}

		text := strings.TrimSpace(scanner.Text())

		if text == "/exit" {
			break
		}

		if text == "/reset" {
			history = []tokenizer.TokenID{tokenizer.TokenBOS}
			fmt.Println("Conversation reset")
			continue
		}

		if text == "" {
			continue
		}

		history = append(history, tokenizer.TokenUser)
		history = append(history, t.Encode(text)...)
		history = append(history, tokenizer.TokenEOT)
		history = append(history, tokenizer.TokenAssistant)

		result := model.GenerateSequence(history, 20)

		if len(result) > 0 {
			last := result[len(result)-1]

			if last == tokenizer.TokenEOT || last == tokenizer.TokenEOS {
				result = result[:len(result)-1]
			}
		}

		history = append(history, result...)
		history = append(history, tokenizer.TokenEOT)

		fmt.Println("Assistant:", t.Decode(result))
	}

	if err := scanner.Err(); err != nil {
		log.Fatal(err)
	}
}

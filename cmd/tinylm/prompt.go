package main

import (
	"bufio"
	"flag"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func runPrompt(args []string) error {
	flags := flag.NewFlagSet("prompt", flag.ContinueOnError)

	ref := flags.String("model", defaultModel, "Model to use")
	temperature := flags.Float64(
		"temperature",
		0.4,
		"Sampling temperature (0 = greedy decoding)",
	)

	if err := flags.Parse(args); err != nil {
		return err
	}

	if flags.NArg() != 0 {
		return fmt.Errorf("unexpected prompt arguments")
	}

	if *temperature < 0 ||
		math.IsNaN(*temperature) ||
		math.IsInf(*temperature, 0) {
		return fmt.Errorf("invalid temperature")
	}

	cache, err := loadModel(*ref)
	if err != nil {
		return err
	}

	fmt.Println("Model:", *ref)
	fmt.Println("Temperature:", *temperature)

	return prompt(cache.Tokenizer, cache.Model, *temperature)
}

func prompt(
	t *tokenizer.BPETokenizer,
	m *model.LanguageModel,
	temperature float64,
) error {
	scanner := bufio.NewScanner(os.Stdin)
	history := []tokenizer.TokenID{tokenizer.TokenBOS}
	colors := []string{"\033[1;34m", "\033[1;32m"}

	printToken := func(token tokenizer.TokenID, index int) {
		fmt.Printf("%s%s\033[0m",
			colors[index%len(colors)],
			t.Decode([]tokenizer.TokenID{token}),
		)
	}

	fmt.Println("Parameters:", m.ParameterCount())
	fmt.Printf("Parameter memory: %.2f MiB\n",
		float64(m.ParameterCount()*8)/(1024*1024),
	)
	fmt.Println("Context size:", m.ContextSize)
	fmt.Println()

	for {
		fmt.Print("User: ")

		if !scanner.Scan() {
			break
		}

		text := strings.TrimSpace(scanner.Text())

		switch text {
		case "/exit":
			return nil
		case "/reset":
			history = []tokenizer.TokenID{tokenizer.TokenBOS}
			fmt.Println("Conversation reset")
			continue
		case "":
			continue
		}

		tokens := t.Encode(text)

		// Redraw the user input with token colors.
		fmt.Print("\033[1A\r\033[2KUser: ")

		for i, token := range tokens {
			printToken(token, i)
		}

		fmt.Println()

		history = append(history, tokenizer.TokenUser)
		history = append(history, tokens...)
		history = append(history, tokenizer.TokenEOT)
		history = append(history, tokenizer.TokenAssistant)

		fmt.Print("Assistant: ")

		i := 0

		for token := range m.GenerateSequenceIter(history, 20, temperature) {
			if token == tokenizer.TokenEOT || token == tokenizer.TokenEOS {
				break
			}

			history = append(history, token)
			printToken(token, i)
			i++
		}

		history = append(history, tokenizer.TokenEOT)

		fmt.Println()
	}

	return scanner.Err()
}

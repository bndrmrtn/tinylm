package main

import (
	"bufio"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"unicode/utf8"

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

func decodeChunk(pending []byte, chunk string) (string, []byte) {
	pending = append(pending, chunk...)

	var output strings.Builder

	for len(pending) > 0 && utf8.FullRune(pending) {
		r, size := utf8.DecodeRune(pending)
		output.WriteRune(r)
		pending = pending[size:]
	}

	return output.String(), pending
}

func prompt(
	t *tokenizer.BPETokenizer,
	m *model.LanguageModel,
	temperature float64,
) error {
	debug := os.Getenv("TINYLM_DEBUG") == "1"
	scanner := bufio.NewScanner(os.Stdin)
	history := []tokenizer.TokenID{tokenizer.TokenBOS}
	colors := []string{"\033[1;34m", "\033[1;32m"}

	var pending []byte

	printToken := func(token tokenizer.TokenID, index int) {
		chunk := t.Decode([]tokenizer.TokenID{token})

		var output string
		output, pending = decodeChunk(pending, chunk)

		if output != "" {
			fmt.Printf("%s%s\033[0m",
				colors[index%len(colors)],
				output,
			)
		}
	}

	flushTokens := func() {
		if len(pending) > 0 {
			fmt.Print("\uFFFD")
			pending = nil
		}
	}

	fmt.Println("Parameters:", m.ParameterCount())
	fmt.Printf("Parameter memory: %.2f MiB\n",
		float64(m.ParameterCount()*8)/(1024*1024),
	)
	fmt.Println("Context size:", m.ContextSize)
	fmt.Println("Debug:", debug)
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
		case "/debug":
			debug = !debug
			fmt.Println("Debug:", debug)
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

		flushTokens()
		fmt.Println()

		history = append(history, tokenizer.TokenUser)
		history = append(history, tokens...)
		history = append(history, tokenizer.TokenEOT)
		history = append(history, tokenizer.TokenAssistant)

		var traces []string
		var observers []func(tokenizer.TokenID, []float64)

		if debug {
			observers = append(observers, func(
				token tokenizer.TokenID,
				probabilities []float64,
			) {
				traces = append(traces,
					debugPrediction(t, token, probabilities),
				)
			})
		}

		fmt.Print("Assistant: ")

		i := 0

		for token := range m.GenerateSequenceIter(
			history, 20, temperature, observers...,
		) {
			if token == tokenizer.TokenEOT || token == tokenizer.TokenEOS {
				break
			}

			history = append(history, token)
			printToken(token, i)
			i++
		}

		flushTokens()

		history = append(history, tokenizer.TokenEOT)

		fmt.Println()

		if debug {
			fmt.Println("\n\033[90m--- Prediction trace ---")

			for i, trace := range traces {
				fmt.Printf("%02d | %s\n", i+1, trace)
			}

			fmt.Print("------------------------\033[0m\n\n")
		}
	}

	return scanner.Err()
}

func inspectActivations(
	t *tokenizer.BPETokenizer,
	m *model.LanguageModel,
	text string,
) {
	context := []tokenizer.TokenID{
		tokenizer.TokenBOS,
		tokenizer.TokenUser,
	}

	context = append(context, t.Encode(text)...)
	context = append(context,
		tokenizer.TokenEOT,
		tokenizer.TokenAssistant,
	)

	context = model.PadContext(context, m.ContextSize)
	input := m.Embedding.ForwardSequence(context)

	_, caches := m.Network.ForwardCached(input)
	for i, cache := range caches {
		fmt.Printf(
			"Layer %d: raw=[%.4f, %.4f] activation=[%.4f, %.4f]\n",
			i+1,
			slices.Min(cache.RawOutputs),
			slices.Max(cache.RawOutputs),
			slices.Min(cache.Activations),
			slices.Max(cache.Activations),
		)
	}

	for i, cache := range caches[:len(caches)-1] {
		active := 0

		for _, value := range cache.Activations {
			if value > 0 {
				active++
			}
		}

		fmt.Printf(
			"Layer %d: %d/%d active neurons (%.2f%%)\n",
			i+1,
			active,
			len(cache.Activations),
			float64(active)/float64(len(cache.Activations))*100,
		)
	}

	for i, layer := range m.Network.Layers {
		var maxWeight, maxBias float64

		for _, neuron := range layer.Neurons {
			maxBias = max(maxBias, math.Abs(neuron.Bias))

			for _, weight := range neuron.Weights {
				maxWeight = max(maxWeight, math.Abs(weight))
			}
		}

		fmt.Printf(
			"Layer %d: max weight=%.6f, max bias=%.6f\n",
			i+1, maxWeight, maxBias,
		)
	}

	var maxInput float64

	for _, value := range input {
		maxInput = max(maxInput, math.Abs(value))
	}

	fmt.Printf("Max embedding input: %.6f\n", maxInput)
	fmt.Println("PAD embedding:",
		m.Embedding.Weights[tokenizer.TokenPAD],
	)
}

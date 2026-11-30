package model

import "github.com/bndrmrtn/tinylm/internal/tokenizer"

func OneHot(token tokenizer.TokenID, vocabSize int) []float64 {
	if token < 0 || int(token) >= vocabSize {
		panic("Invalid token ID")
	}

	result := make([]float64, vocabSize)
	result[token] = 1

	return result
}

func OneHotSequence(tokens []tokenizer.TokenID, vocabSize int) []float64 {
	result := make([]float64, len(tokens)*vocabSize)

	for i, token := range tokens {
		if token < 0 || int(token) >= vocabSize {
			panic("Invalid token ID")
		}

		result[i*vocabSize+int(token)] = 1
	}

	return result
}

func PadContext(
	tokens []tokenizer.TokenID,
	contextSize int,
) []tokenizer.TokenID {
	size := len(tokens)

	if size == contextSize {
		return tokens
	}

	if size > contextSize {
		return tokens[size-contextSize:]
	}

	result := make([]tokenizer.TokenID, 0, contextSize)
	for range contextSize - size {
		result = append(result, tokenizer.TokenPAD)
	}

	return append(result, tokens...)

}

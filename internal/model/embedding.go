package model

import (
	"math/rand/v2"

	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type Embedding struct {
	Weights       [][]float64
	VocabSize     int
	EmbeddingSize int
}

func NewEmbedding(vocabSize, embeddingSize int) *Embedding {
	weights := make([][]float64, vocabSize)

	for i := range vocabSize {
		weights[i] = make([]float64, embeddingSize)

		if tokenizer.TokenID(i) == tokenizer.TokenPAD {
			continue
		}

		for j := range embeddingSize {
			weights[i][j] = rand.Float64()*0.2 - 0.1
		}
	}

	return &Embedding{
		Weights:       weights,
		VocabSize:     vocabSize,
		EmbeddingSize: embeddingSize,
	}
}

func (e *Embedding) Forward(token tokenizer.TokenID) []float64 {
	if token < 0 || int(token) >= len(e.Weights) {
		panic("Invalid token ID")
	}

	return e.Weights[token]
}

func (e *Embedding) ForwardSequence(tokens []tokenizer.TokenID) []float64 {
	result := make([]float64, 0, len(tokens)*e.EmbeddingSize)

	for _, token := range tokens {
		result = append(result, e.Forward(token)...)
	}

	return result
}

func (e *Embedding) Backward(
	token tokenizer.TokenID,
	gradients []float64,
	learningRate float64,
) {
	if token == tokenizer.TokenPAD {
		return
	}

	if token < 0 || int(token) >= len(e.Weights) {
		panic("Invalid token ID")
	}

	if len(e.Weights[token]) != len(gradients) {
		panic("Invalid gradient size")
	}

	for i, gradient := range gradients {
		e.Weights[token][i] -= learningRate * gradient
	}
}

func (e *Embedding) BackwardSequence(
	tokens []tokenizer.TokenID,
	gradients []float64,
	learningRate float64,
) {
	if len(gradients) != len(tokens)*e.EmbeddingSize {
		panic("Invalid gradient size")
	}

	for i, token := range tokens {
		start := i * e.EmbeddingSize
		end := start + e.EmbeddingSize

		e.Backward(token, gradients[start:end], learningRate)
	}
}

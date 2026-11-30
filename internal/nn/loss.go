package nn

import (
	"math"
	"slices"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func SquaredLoss(outputs, expected []float64) float64 {
	if len(outputs) != len(expected) {
		panic("Output size mismatch")
	}

	var loss float64
	for i := range len(outputs) {
		err := outputs[i] - expected[i]
		loss += err * err
	}
	return loss
}

func SquaredLossGradients(outputs, expected []float64) []float64 {
	size := len(expected)
	if len(outputs) != size {
		panic("Output size mismatch")
	}

	var results = make([]float64, size)
	for i := range size {
		err := outputs[i] - expected[i]
		results[i] = 2 * err
	}

	return results
}

func CrossEntropyLoss(probabilities []float64, expected tokenizer.TokenID) float64 {
	if expected < 0 || int(expected) >= len(probabilities) {
		panic("Invalid expected token")
	}
	return -math.Log(probabilities[expected])
}

func CrossEntropyGradients(probabilities []float64, expected tokenizer.TokenID) []float64 {
	if expected < 0 || int(expected) >= len(probabilities) {
		panic("Invalid expected token")
	}

	result := slices.Clone(probabilities)
	result[expected] -= 1

	return result
}

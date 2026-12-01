package nn

import (
	"math"
	"slices"
)

func ReLU(x float64) float64 {
	if x < 0 {
		return 0
	}
	return x
}

func ReLUDerivative(x float64) float64 {
	if x <= 0 {
		return 0
	}

	return 1
}

const leakyAlpha = 0.01

func LeakyReLU(x float64) float64 {
	if x < 0 {
		return leakyAlpha * x
	}
	return x
}

func LeakyReLUDerivative(x float64) float64 {
	if x < 0 {
		return leakyAlpha
	}

	return 1
}

func Softmax(logits []float64) []float64 {
	if len(logits) == 0 {
		return nil
	}

	peak := slices.Max(logits)
	results := make([]float64, len(logits))
	var sum float64

	for i, logit := range logits {
		results[i] = math.Exp(logit - peak)
		sum += results[i]
	}

	for i := range results {
		results[i] /= sum
	}

	return results
}

package main

func OneHot(token TokenID, vocabSize int) []float64 {
	if token < 0 || int(token) >= vocabSize {
		panic("Invalid token ID")
	}

	result := make([]float64, vocabSize)
	result[token] = 1

	return result
}

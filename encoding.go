package main

func OneHot(token TokenID, vocabSize int) []float64 {
	if token < 0 || int(token) >= vocabSize {
		panic("Invalid token ID")
	}

	result := make([]float64, vocabSize)
	result[token] = 1

	return result
}

func OneHotSequence(tokens []TokenID, vocabSize int) []float64 {
	result := make([]float64, len(tokens)*vocabSize)

	for i, token := range tokens {
		if token < 0 || int(token) >= vocabSize {
			panic("Invalid token ID")
		}

		result[i*vocabSize+int(token)] = 1
	}

	return result
}

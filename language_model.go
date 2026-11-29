package main

type LanguageModel struct {
	Network   *Network
	VocabSize int
}

func NewLanguageModel(vocabSize, hiddenSize int) *LanguageModel {
	return &LanguageModel{
		Network:   NewNetwork(vocabSize, hiddenSize, vocabSize),
		VocabSize: vocabSize,
	}
}

func (m *LanguageModel) Train(ids []TokenID, learningRate float64) float64 {
	count := len(ids)
	if count < 2 {
		return 0
	}

	var loss float64

	for i := range count - 1 {
		input := OneHot(ids[i], m.VocabSize)
		expected := ids[i+1]

		loss += m.Network.TrainToken(input, expected, learningRate)
	}

	return loss / float64(count-1)
}

func (m *LanguageModel) Predict(token TokenID) []float64 {
	input := OneHot(token, m.VocabSize)
	logits := m.Network.Forward(input)

	return Softmax(logits)
}

func (m *LanguageModel) Generate(token TokenID) TokenID {
	result := m.Predict(token)
	maxInx := 0

	for i := range len(result) {
		if result[i] > result[maxInx] {
			maxInx = i
		}
	}

	return TokenID(maxInx)
}

func (m *LanguageModel) GenerateSequence(start TokenID, limit int) []TokenID {
	var result []TokenID
	curr := start

	for range limit {
		curr = m.Generate(curr)
		result = append(result, curr)

		if curr == TokenEOS {
			break
		}
	}

	return result
}

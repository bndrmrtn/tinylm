package model

import (
	"slices"
	"github.com/bndrmrtn/tinylm/internal/nn"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type LanguageModel struct {
	Network     *nn.Network
	VocabSize   int
	ContextSize int
}

func NewLanguageModel(vocabSize, hiddenSize, contextSize int) *LanguageModel {
	return &LanguageModel{
		Network: nn.NewNetwork(
			vocabSize*contextSize,
			hiddenSize,
			vocabSize,
		),
		VocabSize:   vocabSize,
		ContextSize: contextSize,
	}
}

func (m *LanguageModel) Train(
	ids []tokenizer.TokenID,
	learningRate float64,
) float64 {
	count := len(ids) - m.ContextSize
	if count <= 0 {
		return 0
	}

	var loss float64

	for i := range count {
		input := OneHotSequence(
			ids[i:i+m.ContextSize],
			m.VocabSize,
		)

		expected := ids[i+m.ContextSize]

		loss += m.Network.TrainToken(input, expected, learningRate)
	}

	return loss / float64(count)
}

func (m *LanguageModel) Predict(context []tokenizer.TokenID) []float64 {
	if len(context) != m.ContextSize {
		panic("Invalid context size")
	}

	input := OneHotSequence(context, m.VocabSize)
	logits := m.Network.Forward(input)

	return nn.Softmax(logits)
}

func (m *LanguageModel) Generate(context []tokenizer.TokenID) tokenizer.TokenID {
	result := m.Predict(context)
	maxIndex := 0

	for i := range result {
		if result[i] > result[maxIndex] {
			maxIndex = i
		}
	}

	return tokenizer.TokenID(maxIndex)
}

func (m *LanguageModel) GenerateSequence(prompt []tokenizer.TokenID, limit int) []tokenizer.TokenID {
	if len(prompt) < m.ContextSize {
		panic("Prompt is too short")
	}

	context := slices.Clone(prompt[len(prompt)-m.ContextSize:])
	var result []tokenizer.TokenID

	for range limit {
		next := m.Generate(context)
		result = append(result, next)

		if next == tokenizer.TokenEOS {
			break
		}

		context = append(context[1:], next)
	}

	return result
}

package model

import (
	"slices"

	"github.com/bndrmrtn/tinylm/internal/nn"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type LanguageModel struct {
	Network     *nn.Network
	Embedding   *Embedding
	VocabSize   int
	ContextSize int
}

func NewLanguageModel(vocabSize, hiddenSize, contextSize, embeddingSize int) *LanguageModel {
	return &LanguageModel{
		Network: nn.NewNetwork(
			embeddingSize*contextSize,
			hiddenSize,
			vocabSize,
		),
		Embedding:   NewEmbedding(vocabSize, embeddingSize),
		VocabSize:   vocabSize,
		ContextSize: contextSize,
	}
}

func (m *LanguageModel) Train(
	ids []tokenizer.TokenID,
	learningRate float64,
) float64 {
	count := len(ids) - 1
	if count <= 0 {
		return 0
	}

	var loss float64

	for i := 1; i < len(ids); i++ {
		context := PadContext(ids[:i], m.ContextSize)
		expected := ids[i]
		input := m.Embedding.ForwardSequence(context)

		tokenLoss, gradients := m.Network.TrainToken(
			input, expected, learningRate,
		)

		m.Embedding.BackwardSequence(
			context, gradients, learningRate,
		)

		loss += tokenLoss
	}

	return loss / float64(count)
}

func (m *LanguageModel) Predict(context []tokenizer.TokenID) []float64 {
	context = PadContext(context, m.ContextSize)

	input := m.Embedding.ForwardSequence(context)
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
	context := slices.Clone(prompt)
	var result []tokenizer.TokenID

	for range limit {
		next := m.Generate(context)
		result = append(result, next)

		if next == tokenizer.TokenEOS || next == tokenizer.TokenEOT {
			break
		}

		context = append(context, next)
	}

	return result
}

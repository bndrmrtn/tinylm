package model

import (
	"iter"
	"math"
	"math/rand/v2"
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

func (m *LanguageModel) logits(context []tokenizer.TokenID) []float64 {
	context = PadContext(context, m.ContextSize)
	input := m.Embedding.ForwardSequence(context)

	return m.Network.Forward(input)
}

func (m *LanguageModel) Predict(context []tokenizer.TokenID) []float64 {
	return nn.Softmax(m.logits(context))
}

func (m *LanguageModel) GenerateWithProbabilities(
	context []tokenizer.TokenID,
	temperature float64,
) (tokenizer.TokenID, []float64) {
	if temperature < 0 || math.IsNaN(temperature) || math.IsInf(temperature, 0) {
		panic("Invalid temperature")
	}

	logits := m.logits(context)

	for _, token := range []tokenizer.TokenID{
		tokenizer.TokenUNK,
		tokenizer.TokenBOS,
		tokenizer.TokenPAD,
		tokenizer.TokenUser,
		tokenizer.TokenAssistant,
		tokenizer.TokenSystem,
	} {
		logits[token] = math.Inf(-1)
	}

	best := 0
	for i, value := range logits {
		if value > logits[best] {
			best = i
		}
	}

	// Greedy decoding
	if temperature == 0 {
		return tokenizer.TokenID(best), nn.Softmax(logits)
	}

	// Scale logits before softmax
	maxLogit := logits[best]

	for i := range logits {
		logits[i] = (logits[i] - maxLogit) / temperature
	}

	probabilities := nn.Softmax(logits)

	// Sample from the probability distribution
	random := rand.Float64()
	var cumulative float64

	for i, probability := range probabilities {
		cumulative += probability

		if random < cumulative {
			return tokenizer.TokenID(i), probabilities
		}
	}

	return tokenizer.TokenID(best), probabilities
}

func (m *LanguageModel) Generate(
	context []tokenizer.TokenID,
	temperature float64,
) tokenizer.TokenID {
	token, _ := m.GenerateWithProbabilities(context, temperature)
	return token
}

func (m *LanguageModel) GenerateSequence(
	prompt []tokenizer.TokenID,
	limit int,
	temperature float64,
) []tokenizer.TokenID {
	return slices.Collect(
		m.GenerateSequenceIter(prompt, limit, temperature),
	)
}

func (m *LanguageModel) GenerateSequenceIter(
	prompt []tokenizer.TokenID,
	limit int,
	temperature float64,
	observers ...func(tokenizer.TokenID, []float64),
) iter.Seq[tokenizer.TokenID] {
	return func(yield func(tokenizer.TokenID) bool) {
		context := slices.Clone(prompt)

		for range limit {
			next, probabilities := m.GenerateWithProbabilities(
				context, temperature,
			)

			for _, observer := range observers {
				observer(next, probabilities)
			}

			if !yield(next) {
				return
			}

			if next == tokenizer.TokenEOS || next == tokenizer.TokenEOT {
				return
			}

			context = append(context, next)
		}
	}
}

func (m *LanguageModel) ParameterCount() int {
	count := 0

	for _, weights := range m.Embedding.Weights {
		count += len(weights)
	}

	for _, layer := range m.Network.Layers {
		for _, neuron := range layer.Neurons {
			count += len(neuron.Weights)
			count++ // Bias
		}
	}

	return count
}

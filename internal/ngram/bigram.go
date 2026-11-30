package ngram

import "github.com/bndrmrtn/tinylm/internal/tokenizer"

type Bigram struct {
	Counts map[tokenizer.TokenID]map[tokenizer.TokenID]int
}

func NewBigram() *Bigram {
	return &Bigram{
		Counts: make(map[tokenizer.TokenID]map[tokenizer.TokenID]int),
	}
}

func (m *Bigram) Train(ids []tokenizer.TokenID) {
	for i := 0; i+1 < len(ids); i++ {
		curr := ids[i]
		next := ids[i+1]

		if m.Counts[curr] == nil {
			m.Counts[curr] = make(map[tokenizer.TokenID]int)
		}

		m.Counts[curr][next]++
	}
}

func (m *Bigram) Predict(token tokenizer.TokenID) map[tokenizer.TokenID]float64 {
	data, ok := m.Counts[token]
	if !ok {
		return nil
	}

	var (
		result = make(map[tokenizer.TokenID]float64)
		count  int
	)

	for _, value := range data {
		count += value
	}

	for key, value := range data {
		result[key] = float64(value) / float64(count)
	}

	return result
}

func (m *Bigram) Generate(token tokenizer.TokenID) tokenizer.TokenID {
	data := m.Predict(token)
	var bestToken tokenizer.TokenID = -1

	for key, value := range data {
		if bestToken == -1 || value > data[bestToken] {
			bestToken = key
		}
	}

	if bestToken == -1 {
		return tokenizer.TokenEOS
	}

	return bestToken
}

func (m *Bigram) GenerateSequence(start tokenizer.TokenID, limit int) []tokenizer.TokenID {
	tokens := []tokenizer.TokenID{}
	curr := start

	for range limit {
		if curr == tokenizer.TokenEOS {
			break
		}

		curr = m.Generate(curr)
		tokens = append(tokens, curr)
	}

	return tokens
}

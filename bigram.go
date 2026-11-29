package main

type Bigram struct {
	Counts map[TokenID]map[TokenID]int
}

func NewBigram() *Bigram {
	return &Bigram{
		Counts: make(map[TokenID]map[TokenID]int),
	}
}

func (m *Bigram) Train(ids []TokenID) {
	for i := 0; i+1 < len(ids); i++ {
		curr := ids[i]
		next := ids[i+1]

		if m.Counts[curr] == nil {
			m.Counts[curr] = make(map[TokenID]int)
		}

		m.Counts[curr][next]++
	}
}

func (m *Bigram) Predict(token TokenID) map[TokenID]float64 {
	data, ok := m.Counts[token]
	if !ok {
		return nil
	}

	var (
		result = make(map[TokenID]float64)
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

func (m *Bigram) Generate(token TokenID) TokenID {
	data := m.Predict(token)
	var bestToken TokenID = -1

	for key, value := range data {
		if bestToken == -1 || value > data[bestToken] {
			bestToken = key
		}
	}

	if bestToken == -1 {
		return TokenEOS
	}

	return bestToken
}

func (m *Bigram) GenerateSequence(start TokenID, limit int) []TokenID {
	tokens := []TokenID{}
	curr := start

	for range limit {
		if curr == TokenEOS {
			break
		}

		curr = m.Generate(curr)
		tokens = append(tokens, curr)
	}

	return tokens
}

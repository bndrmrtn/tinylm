package tokenizer

import "strings"

type TokenID int

const (
	TokenUNK TokenID = iota
	TokenBOS         // beginning of sequence
	TokenEOS         // end of sequence
	TokenUser
	TokenAssistant
	TokenSystem
	TokenPAD // padding
	TokenEOT // end of turn

	specialTokenCount
)

type Tokenizer struct {
	Vocabulary map[string]TokenID
	Tokens     []string
}

func NewTokenizer() *Tokenizer {
	t := &Tokenizer{
		Vocabulary: make(map[string]TokenID),
	}

	t.register(TokenUNK, "<unk>")
	t.register(TokenBOS, "<bos>")
	t.register(TokenEOS, "<eos>")
	t.register(TokenUser, "<user>")
	t.register(TokenAssistant, "<assistant>")
	t.register(TokenSystem, "<system>")
	t.register(TokenPAD, "<pad>")
	t.register(TokenEOT, "<eot>")

	return t
}

func (t *Tokenizer) register(id TokenID, text string) {
	if id != TokenID(len(t.Tokens)) {
		panic("Invalid special token order")
	}

	if _, exists := t.Vocabulary[text]; exists {
		panic("Duplicate special token: " + text)
	}

	t.AddToken(text)
}

func (t *Tokenizer) AddToken(token string) TokenID {
	if id, exists := t.Vocabulary[token]; exists {
		return id
	}

	id := TokenID(len(t.Tokens))

	t.Tokens = append(t.Tokens, token)
	t.Vocabulary[token] = id

	return id
}

func (t *Tokenizer) Learn(text string) {
	for token := range strings.FieldsSeq(text) {
		t.AddToken(token)
	}
}

func (t *Tokenizer) Encode(text string) []TokenID {
	var ids []TokenID

	for token := range strings.FieldsSeq(text) {
		id, exists := t.Vocabulary[token]

		if !exists || id.IsSpecial() {
			id = TokenUNK
		}

		ids = append(ids, id)
	}

	return ids
}

func (t *Tokenizer) Decode(ids []TokenID) string {
	tokens := make([]string, len(ids))

	for i, id := range ids {
		if id < 0 || int(id) >= len(t.Tokens) {
			id = TokenUNK
		}

		tokens[i] = t.Tokens[id]
	}

	return strings.Join(tokens, " ")
}

func (t *Tokenizer) Size() int {
	return len(t.Tokens)
}

func (id TokenID) IsSpecial() bool {
	return id >= 0 && id < specialTokenCount
}

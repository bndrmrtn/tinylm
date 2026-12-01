package tokenizer

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTokenizerInitialization(t *testing.T) {
	tok := NewTokenizer()

	assert.Equal(t, int(specialTokenCount), tok.Size())
	assert.Equal(t, TokenUNK, tok.Vocabulary["<unk>"])
	assert.Equal(t, TokenBOS, tok.Vocabulary["<bos>"])
	assert.Equal(t, TokenEOS, tok.Vocabulary["<eos>"])
}

func TestTokenizerRegisterInvalidOrder(t *testing.T) {
	tok := NewTokenizer()

	assert.Panics(t, func() {
		tok.register(0, "test")
	})
}

func TestTokenizerRegisterDuplicate(t *testing.T) {
	tok := NewTokenizer()

	assert.Panics(t, func() {
		tok.register(TokenID(tok.Size()), "<bos>")
	})
}

func TestTokenizerAddToken(t *testing.T) {
	tok := NewTokenizer()
	size := tok.Size()

	id := tok.AddToken("hello")

	assert.Equal(t, TokenID(size), id)
	assert.Equal(t, size+1, tok.Size())
	assert.Equal(t, id, tok.Vocabulary["hello"])
	assert.Equal(t, "hello", tok.Tokens[id])
}

func TestTokenizerAddDuplicate(t *testing.T) {
	tok := NewTokenizer()
	size := tok.Size()

	first := tok.AddToken("hello")
	second := tok.AddToken("hello")

	assert.Equal(t, first, second)
	assert.Equal(t, size+1, tok.Size())
}

func TestTokenizerLearn(t *testing.T) {
	tok := NewTokenizer()
	size := tok.Size()

	tok.Learn("hello world hello")

	assert.Contains(t, tok.Vocabulary, "hello")
	assert.Contains(t, tok.Vocabulary, "world")
	assert.Equal(t, size+2, tok.Size())
}

func TestTokenizerEncode(t *testing.T) {
	tok := NewTokenizer()
	tok.Learn("hello world")

	assert.Equal(t, []TokenID{
		tok.Vocabulary["hello"],
		tok.Vocabulary["world"],
	}, tok.Encode("hello world"))
}

func TestTokenizerEncodeUnknown(t *testing.T) {
	tok := NewTokenizer()

	assert.Equal(t, []TokenID{TokenUNK}, tok.Encode("unknown"))
}

func TestTokenizerSpecialTokenInjection(t *testing.T) {
	tok := NewTokenizer()

	assert.Equal(t, []TokenID{
		TokenUNK,
		TokenUNK,
	}, tok.Encode("<bos> <eos>"))
}

func TestTokenizerDecode(t *testing.T) {
	tok := NewTokenizer()
	tok.Learn("hello world")

	assert.Equal(t, "hello world", tok.Decode(tok.Encode("hello world")))
}

func TestTokenizerDecodeInvalidIDs(t *testing.T) {
	tok := NewTokenizer()

	assert.Equal(t, "<unk> <unk>", tok.Decode([]TokenID{-1, 99999}))
}

func TestTokenizerEmptyInput(t *testing.T) {
	tok := NewTokenizer()

	assert.Empty(t, tok.Encode(""))
	assert.Empty(t, tok.Decode(nil))
}

func TestTokenizerWhitespace(t *testing.T) {
	tok := NewTokenizer()
	tok.Learn("hello world")

	assert.Equal(t, "hello world", tok.Decode(tok.Encode("hello \n\t world")))
}

func TestTokenIDIsSpecial(t *testing.T) {
	for id := TokenID(0); id < specialTokenCount; id++ {
		assert.True(t, id.IsSpecial())
	}

	assert.False(t, TokenID(-1).IsSpecial())
	assert.False(t, specialTokenCount.IsSpecial())
	assert.False(t, TokenID(999).IsSpecial())
}

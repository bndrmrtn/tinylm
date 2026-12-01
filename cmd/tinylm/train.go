package main

import (
	"fmt"
	"strings"
	"time"

	"github.com/bndrmrtn/tinylm/internal/dataset"
	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/storage"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func runTrain(args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("usage: tinylm train <name:version>")
	}

	ref := args[0]

	if err := ensureModelAvailable(ref); err != nil {
		return err
	}

	config, err := loadConfig()
	if err != nil {
		return err
	}

	d := &dataset.Dataset{}

	for _, path := range config.Data {
		loaded, err := dataset.LoadDataset(path)
		if err != nil {
			return err
		}

		d.Conversations = append(
			d.Conversations,
			loaded.Conversations...,
		)

		fmt.Printf("Loaded %s (%d conversations)\n",
			path, len(loaded.Conversations))
	}

	if len(d.Conversations) == 0 {
		return fmt.Errorf("dataset is empty")
	}

	var t *tokenizer.BPETokenizer
	var m *model.LanguageModel

	if config.From != "" {
		cache, err := loadModel(config.From)
		if err != nil {
			return err
		}

		t = cache.Tokenizer
		m = cache.Model

		fmt.Println("Continuing training from", config.From)
	} else {
		t = tokenizer.NewBPETokenizer()

		if config.VocabSize < t.Size() ||
			config.ContextSize <= 0 ||
			config.HiddenSize <= 0 ||
			config.EmbeddingSize <= 0 {
			return fmt.Errorf("invalid model architecture")
		}

		fmt.Println("Training tokenizer...")
		d.Learn(t, config.VocabSize)

		m = model.NewLanguageModel(
			t.Size(),
			config.HiddenSize,
			config.ContextSize,
			config.EmbeddingSize,
		)
	}

	train(d, t, m, config)

	if err := saveModel(ref, &storage.ModelCache{
		Model:     m,
		Tokenizer: t,
	}); err != nil {
		return err
	}

	fmt.Println("Model saved as", ref)

	return nil
}

func train(
	d *dataset.Dataset,
	t *tokenizer.BPETokenizer,
	m *model.LanguageModel,
	config *Config,
) {
	encoded := make([][]tokenizer.TokenID, len(d.Conversations))

	for i, conversation := range d.Conversations {
		encoded[i] = conversation.Encode(t)
	}

	total := config.Epochs * len(encoded)
	completed := 0

	start := time.Now()
	lastUpdate := start

	fmt.Println("\n\033[1;32mTinyLM Training\033[0m")
	fmt.Printf("Conversations: %d\n", len(encoded))
	fmt.Printf("Parameters:    %d\n", m.ParameterCount())
	fmt.Printf("Vocabulary:    %d\n", t.Size())
	fmt.Printf("Context size:  %d\n", m.ContextSize)
	fmt.Printf("Embedding:     %d\n", m.Embedding.EmbeddingSize)
	fmt.Printf("Learning rate: %g\n", config.LearningRate)
	fmt.Printf("Epochs:        %d\n\n", config.Epochs)

	for epoch := range config.Epochs {
		var loss float64

		for i, ids := range encoded {
			loss += m.Train(ids, config.LearningRate)
			completed++

			if time.Since(lastUpdate) >= 200*time.Millisecond ||
				completed == total {
				printProgress(
					epoch+1,
					config.Epochs,
					completed,
					total,
					loss/float64(i+1),
					start,
				)

				lastUpdate = time.Now()
			}
		}
	}

	fmt.Printf(
		"\n\n\033[32mTraining completed in %s\033[0m\n",
		time.Since(start).Round(time.Second),
	)
}

func printProgress(
	epoch, epochs, completed, total int,
	loss float64,
	start time.Time,
) {
	const width = 25

	progress := float64(completed) / float64(total)
	filled := int(progress * width)

	elapsed := time.Since(start)
	speed := float64(completed) / elapsed.Seconds()

	eta := time.Duration(
		float64(total-completed) / speed * float64(time.Second),
	)

	bar := strings.Repeat("━", filled)
	remaining := strings.Repeat("─", width-filled)

	fmt.Printf(
		"\r\033[K\033[32m%s\033[90m%s\033[0m %5.1f%% | Epoch %d/%d | Loss %.6f | %.0f samples/s | ETA %s",
		bar,
		remaining,
		progress*100,
		epoch,
		epochs,
		loss,
		speed,
		eta.Round(time.Second),
	)
}

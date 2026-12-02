package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/gob"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/bndrmrtn/tinylm/internal/dataset"
	"github.com/bndrmrtn/tinylm/internal/model"
	"github.com/bndrmrtn/tinylm/internal/storage"
	"github.com/bndrmrtn/tinylm/internal/tokenizer"
	"gopkg.in/yaml.v3"
)

func runTrain(args []string) (err error) {
	if len(args) < 1 || len(args) > 2 {
		return fmt.Errorf("usage: tinylm train <name:version> [--resume]")
	}

	resume := len(args) == 2 && args[1] == "--resume"

	if len(args) == 2 && !resume {
		return fmt.Errorf("unknown argument %q", args[1])
	}

	ctx, stop := signal.NotifyContext(
		context.Background(),
		os.Interrupt,
		syscall.SIGTERM,
	)
	defer stop()

	ref := args[0]

	path, err := modelPath(ref)
	if err != nil {
		return err
	}

	dir := filepath.Dir(path)
	checkpointPath := filepath.Join(dir, "model.part.gob")

	if resume {
		if _, err := os.Stat(path); err == nil {
			return fmt.Errorf("model %q is already completed", ref)
		} else if !os.IsNotExist(err) {
			return err
		}
	} else {
		if err := os.MkdirAll(filepath.Dir(dir), 0755); err != nil {
			return err
		}

		if err := os.Mkdir(dir, 0755); err != nil {
			return fmt.Errorf("cannot create model version: %w", err)
		}
	}

	// Prevent concurrent training of the same version.
	lock, err := os.OpenFile(
		filepath.Join(dir, ".train.lock"),
		os.O_CREATE|os.O_RDWR,
		0600,
	)
	if err != nil {
		return err
	}
	defer lock.Close()

	if err := syscall.Flock(
		int(lock.Fd()),
		syscall.LOCK_EX|syscall.LOCK_NB,
	); err != nil {
		return fmt.Errorf("model is locked: %w", err)
	}

	logFile, err := os.OpenFile(
		filepath.Join(dir, "progress.log"),
		os.O_CREATE|os.O_APPEND|os.O_WRONLY,
		0644,
	)
	if err != nil {
		return err
	}
	defer logFile.Close()

	logger := log.New(logFile, "", log.LstdFlags)

	defer func() {
		if err != nil {
			logger.Printf("Training failed: %v", err)
		}
	}()

	configPath := "config.yaml"
	if resume {
		configPath = filepath.Join(dir, "config.yaml")
	}

	configData, err := os.ReadFile(configPath)
	if err != nil {
		return err
	}

	var config Config

	decoder := yaml.NewDecoder(bytes.NewReader(configData))
	decoder.KnownFields(true)

	if err := decoder.Decode(&config); err != nil {
		return err
	}

	if config.Epochs <= 0 ||
		config.LearningRate <= 0 ||
		math.IsNaN(config.LearningRate) ||
		math.IsInf(config.LearningRate, 0) {
		return fmt.Errorf("invalid training configuration")
	}

	configHash := sha256.Sum256(configData)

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

	var cache *storage.ModelCache

	switch {
	case resume:
		cache, err = storage.LoadModel(checkpointPath)
		if err != nil {
			return err
		}

		if cache.Training == nil {
			return fmt.Errorf("checkpoint has no training state")
		}

		if cache.Training.ConfigHash != configHash {
			return fmt.Errorf("training configuration has changed")
		}

		fmt.Println("Resuming training:", ref)

	case config.From != "":
		parent, err := loadModel(config.From)
		if err != nil {
			return err
		}

		cache = &storage.ModelCache{
			Model:     parent.Model,
			Tokenizer: parent.Tokenizer,
			Training:  &storage.TrainingState{},
		}

		fmt.Println("Continuing training from", config.From)

	default:
		t := tokenizer.NewBPETokenizer()

		if config.VocabSize < t.Size() ||
			config.ContextSize <= 0 ||
			config.HiddenSize <= 0 ||
			config.EmbeddingSize <= 0 {
			return fmt.Errorf("invalid model architecture")
		}

		fmt.Println("Training tokenizer...")
		d.Learn(t, config.VocabSize)

		cache = &storage.ModelCache{
			Tokenizer: t,
			Model: model.NewLanguageModel(
				t.Size(),
				config.HiddenSize,
				config.ContextSize,
				config.EmbeddingSize,
			),
			Training: &storage.TrainingState{},
		}
	}

	encoded := make([][]tokenizer.TokenID, len(d.Conversations))

	for i, conversation := range d.Conversations {
		encoded[i] = conversation.Encode(cache.Tokenizer)

		if len(encoded[i]) < 2 {
			return fmt.Errorf("invalid conversation at index %d", i)
		}
	}

	hash := sha256.New()

	if err := gob.NewEncoder(hash).Encode(encoded); err != nil {
		return err
	}

	var dataHash [32]byte
	copy(dataHash[:], hash.Sum(nil))

	state := cache.Training

	if resume {
		if state.DataHash != dataHash {
			return fmt.Errorf("training dataset has changed")
		}

		if state.Epoch < 0 ||
			state.Epoch > config.Epochs ||
			state.NextConversation < 0 ||
			state.NextConversation >= len(encoded) ||
			len(state.History) != state.Epoch ||
			(state.Epoch == config.Epochs &&
				state.NextConversation != 0) {
			return fmt.Errorf("invalid checkpoint state")
		}
	} else {
		state.ConfigHash = configHash
		state.DataHash = dataHash

		if err := storage.WriteAtomic(
			filepath.Join(dir, "config.yaml"),
			func(w io.Writer) error {
				_, err := w.Write(configData)
				return err
			},
		); err != nil {
			return err
		}
	}

	logger.Printf(
		"Training started: resume=%t epoch=%d conversation=%d parameters=%d",
		resume,
		state.Epoch+1,
		state.NextConversation,
		cache.Model.ParameterCount(),
	)

	if err := saveCheckpoint(dir, cache); err != nil {
		return err
	}

	if err := train(
		ctx,
		encoded,
		cache,
		&config,
		dir,
		logger,
	); err != nil {
		return err
	}

	if state.Epoch < config.Epochs {
		fmt.Println("Checkpoint saved:", checkpointPath)
		fmt.Printf("Resume with: make train MODEL=%s RESUME=1\n", ref)
		return nil
	}

	if err := os.Rename(checkpointPath, path); err != nil {
		return err
	}

	logger.Println("Training completed")

	fmt.Println("Model saved as", ref)
	fmt.Println("Model path:", path)

	if len(state.History) > 0 {
		last := state.History[len(state.History)-1]

		fmt.Printf("Final loss:       %.6f\n", last.Loss)
		fmt.Printf("Final perplexity: %.2f\n", last.Perplexity)
	}

	return nil
}

func train(
	ctx context.Context,
	encoded [][]tokenizer.TokenID,
	cache *storage.ModelCache,
	config *Config,
	dir string,
	logger *log.Logger,
) error {
	m := cache.Model
	state := cache.Training

	total := config.Epochs * len(encoded)

	completed := state.Epoch*len(encoded) +
		state.NextConversation

	sessionCompleted := completed

	start := time.Now()
	lastUpdate := start

	fmt.Println("\n\033[1;32mTinyLM Training\033[0m")
	fmt.Printf("Conversations: %d\n", len(encoded))
	fmt.Printf("Parameters:    %d\n", m.ParameterCount())
	fmt.Printf("Vocabulary:    %d\n", cache.Tokenizer.Size())
	fmt.Printf("Context size:  %d\n", m.ContextSize)
	fmt.Printf("Embedding:     %d\n", m.Embedding.EmbeddingSize)
	fmt.Printf("Learning rate: %g\n", config.LearningRate)
	fmt.Printf("Epochs:        %d\n\n", config.Epochs)

	for state.Epoch < config.Epochs {
		for state.NextConversation < len(encoded) {
			if ctx.Err() != nil {
				fmt.Print("\n\033[33mTraining interrupted\033[0m\n")

				logger.Printf(
					"Interrupted at epoch=%d conversation=%d",
					state.Epoch+1,
					state.NextConversation,
				)

				return saveCheckpoint(dir, cache)
			}

			ids := encoded[state.NextConversation]

			sampleStart := time.Now()

			loss := m.Train(ids, config.LearningRate)

			if math.IsNaN(loss) || math.IsInf(loss, 0) {
				return fmt.Errorf(
					"non-finite loss at epoch %d, conversation %d",
					state.Epoch+1,
					state.NextConversation,
				)
			}

			// Weight the loss by the number of predicted tokens.
			tokens := len(ids) - 1

			state.LossSum += loss * float64(tokens)
			state.TokenCount += tokens
			state.EpochDuration += time.Since(sampleStart)
			state.NextConversation++

			completed++

			if time.Since(lastUpdate) >= 200*time.Millisecond ||
				state.NextConversation == len(encoded) {
				printProgress(
					state.Epoch+1,
					config.Epochs,
					completed,
					sessionCompleted,
					total,
					state.LossSum/float64(state.TokenCount),
					start,
				)

				lastUpdate = time.Now()
			}
		}

		loss := state.LossSum / float64(state.TokenCount)

		metrics := storage.EpochMetrics{
			Epoch:      state.Epoch + 1,
			Loss:       loss,
			Perplexity: math.Exp(loss),
			Duration:   state.EpochDuration,
		}

		state.History = append(state.History, metrics)

		state.Epoch++
		state.NextConversation = 0
		state.LossSum = 0
		state.TokenCount = 0
		state.EpochDuration = 0

		if err := saveCheckpoint(dir, cache); err != nil {
			return err
		}

		logger.Printf(
			"Epoch %d/%d | loss=%.6f | perplexity=%.2f | duration=%s",
			metrics.Epoch,
			config.Epochs,
			metrics.Loss,
			metrics.Perplexity,
			metrics.Duration.Round(time.Millisecond),
		)
	}

	fmt.Printf(
		"\n\033[32mTraining completed in %s (current session)\033[0m\n",
		time.Since(start).Round(time.Second),
	)

	return nil
}

func saveCheckpoint(
	dir string,
	cache *storage.ModelCache,
) error {
	if err := storage.SaveModel(
		filepath.Join(dir, "model.part.gob"),
		cache,
	); err != nil {
		return err
	}

	return storage.WriteAtomic(
		filepath.Join(dir, "metrics.csv"),
		func(w io.Writer) error {
			writer := csv.NewWriter(w)

			if err := writer.Write([]string{
				"epoch",
				"loss",
				"perplexity",
				"duration_seconds",
			}); err != nil {
				return err
			}

			for _, metrics := range cache.Training.History {
				if err := writer.Write([]string{
					strconv.Itoa(metrics.Epoch),
					fmt.Sprintf("%.8f", metrics.Loss),
					fmt.Sprintf("%.8f", metrics.Perplexity),
					fmt.Sprintf("%.3f", metrics.Duration.Seconds()),
				}); err != nil {
					return err
				}
			}

			writer.Flush()
			return writer.Error()
		},
	)
}

func printProgress(
	epoch, epochs, completed, sessionCompleted, total int,
	loss float64,
	start time.Time,
) {
	const width = 25

	progress := float64(completed) / float64(total)
	filled := int(progress * width)

	elapsed := time.Since(start)
	speed := float64(completed-sessionCompleted) /
		elapsed.Seconds()

	var eta time.Duration

	if speed > 0 {
		eta = time.Duration(
			float64(total-completed) /
				speed * float64(time.Second),
		)
	}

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

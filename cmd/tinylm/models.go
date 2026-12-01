package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/bndrmrtn/tinylm/internal/storage"
)

const modelsDir = "bin/models"

var modelPartPattern = regexp.MustCompile(
	`^[a-zA-Z0-9][a-zA-Z0-9._-]*$`,
)

func modelPath(ref string) (string, error) {
	name, version, found := strings.Cut(ref, ":")

	if !found ||
		!modelPartPattern.MatchString(name) ||
		!modelPartPattern.MatchString(version) {
		return "", fmt.Errorf("invalid model reference %q, expected name:version", ref)
	}

	return filepath.Join(modelsDir, name, version, "model.gob"), nil
}

func loadModel(ref string) (*storage.ModelCache, error) {
	path, err := modelPath(ref)
	if err != nil {
		return nil, err
	}

	return storage.LoadModel(path)
}

func ensureModelAvailable(ref string) error {
	path, err := modelPath(ref)
	if err != nil {
		return err
	}

	_, err = os.Lstat(filepath.Dir(path))

	if err == nil {
		return fmt.Errorf("model %q already exists", ref)
	}

	if !os.IsNotExist(err) {
		return err
	}

	return nil
}

func saveModel(ref string, cache *storage.ModelCache) error {
	path, err := modelPath(ref)
	if err != nil {
		return err
	}

	dir := filepath.Dir(path)

	if err := os.MkdirAll(filepath.Dir(dir), 0755); err != nil {
		return err
	}

	// Prevent overwriting existing versions.
	if err := os.Mkdir(dir, 0755); err != nil {
		return err
	}

	if err := storage.SaveModel(path, cache); err != nil {
		_ = os.Remove(path)
		_ = os.Remove(dir)
		return err
	}

	return nil
}

func runModels() error {
	paths, err := filepath.Glob(
		filepath.Join(modelsDir, "*", "*", "model.gob"),
	)
	if err != nil {
		return err
	}

	if len(paths) == 0 {
		fmt.Println("No trained models found")
		return nil
	}

	fmt.Printf("%-30s %s\n", "MODEL", "SIZE")

	for _, path := range paths {
		dir := filepath.Dir(path)
		version := filepath.Base(dir)
		name := filepath.Base(filepath.Dir(dir))

		info, err := os.Stat(path)
		if err != nil {
			return err
		}

		fmt.Printf(
			"%-30s %.2f MiB\n",
			name+":"+version,
			float64(info.Size())/(1024*1024),
		)
	}

	return nil
}
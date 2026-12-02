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

	cache, err := storage.LoadModel(path)

	if !os.IsNotExist(err) {
		return cache, err
	}

	cache, err = storage.LoadModel(
		filepath.Join(filepath.Dir(path), "model.part.gob"),
	)

	if err == nil {
		fmt.Println("Using partial model:", ref)
	}

	return cache, err
}

func runModels() error {
	paths, err := filepath.Glob(
		filepath.Join(modelsDir, "*", "*", "model*.gob"),
	)
	if err != nil {
		return err
	}

	if len(paths) == 0 {
		fmt.Println("No trained models found")
		return nil
	}

	fmt.Printf("%-30s %-12s %s\n", "MODEL", "STATUS", "SIZE")

	for _, path := range paths {
		dir := filepath.Dir(path)
		version := filepath.Base(dir)
		name := filepath.Base(filepath.Dir(dir))

		status := "completed"

		switch filepath.Base(path) {
		case "model.gob":
		case "model.part.gob":
			status = "partial"

			if _, err := os.Stat(filepath.Join(dir, "model.gob")); err == nil {
				continue
			} else if !os.IsNotExist(err) {
				return err
			}
		default:
			continue
		}

		info, err := os.Stat(path)
		if err != nil {
			return err
		}

		fmt.Printf(
			"%-30s %-12s %.2f MiB\n",
			name+":"+version,
			status,
			float64(info.Size())/(1024*1024),
		)
	}

	return nil
}

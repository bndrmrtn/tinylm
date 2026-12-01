package nn

import (
	"slices"

	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type LayerCache struct {
	Inputs      []float64
	RawOutputs  []float64
	Activations []float64
}

type Network struct {
	Layers []*Layer
}

func NewNetwork(sizes ...int) *Network {
	count := len(sizes)
	if len(sizes) < 2 {
		panic("Network requires at least two sizes")
	}

	layers := make([]*Layer, count-1)

	for i := range count - 1 {
		layers[i] = NewLayer(sizes[i], sizes[i+1])
	}

	return &Network{Layers: layers}
}

func (n *Network) Forward(inputs []float64) []float64 {
	for i, layer := range n.Layers {
		inputs = layer.Forward(inputs)

		if i == len(n.Layers)-1 {
			break
		}

		for j := range inputs {
			inputs[j] = LeakyReLU(inputs[j])
		}
	}

	return inputs
}

func (n *Network) ForwardCached(inputs []float64) ([]float64, []LayerCache) {
	caches := make([]LayerCache, len(n.Layers))

	for i, layer := range n.Layers {
		cache := LayerCache{Inputs: inputs}

		cache.RawOutputs = layer.Forward(inputs)
		cache.Activations = slices.Clone(cache.RawOutputs)

		if i != len(n.Layers)-1 {
			for j := range cache.Activations {
				cache.Activations[j] = LeakyReLU(cache.Activations[j])
			}
		}

		caches[i] = cache
		inputs = cache.Activations
	}

	return inputs, caches
}

func (n *Network) Train(
	inputs, expected []float64,
	learningRate float64,
) float64 {
	outputs, caches := n.ForwardCached(inputs)

	loss := SquaredLoss(outputs, expected)
	gradients := SquaredLossGradients(outputs, expected)

	n.Backward(caches, gradients, learningRate)

	return loss
}

func (n *Network) Backward(
	caches []LayerCache,
	gradients []float64,
	learningRate float64,
) []float64 {
	for i, layer := range slices.Backward(n.Layers) {
		cache := caches[i]

		if i != len(n.Layers)-1 {
			for j := range gradients {
				gradients[j] *= LeakyReLUDerivative(cache.RawOutputs[j])
			}
		}

		gradients = layer.Backward(
			cache.Inputs,
			gradients,
			learningRate,
		)
	}

	return gradients
}

func (n *Network) TrainToken(
	inputs []float64,
	expected tokenizer.TokenID,
	learningRate float64,
) (float64, []float64) {
	outputs, caches := n.ForwardCached(inputs)

	probabilities := Softmax(outputs)

	loss := CrossEntropyLoss(outputs, expected)
	gradients := CrossEntropyGradients(probabilities, expected)

	inputGradients := n.Backward(caches, gradients, learningRate)

	return loss, inputGradients
}

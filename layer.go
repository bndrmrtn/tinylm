package main

type Layer struct {
	Neurons []*Neuron
}

func NewLayer(inputSize, neuronCount int) *Layer {
	neurons := make([]*Neuron, neuronCount)
	for i := range neurons {
		neurons[i] = NewNeuron(inputSize)
	}

	return &Layer{Neurons: neurons}
}

func (l *Layer) Forward(inputs []float64) []float64 {
	neuronCount := len(l.Neurons)
	var result = make([]float64, neuronCount)
	for i := range neuronCount {
		result[i] = l.Neurons[i].Forward(inputs)
	}
	return result
}

func (l *Layer) Backward(
	inputs []float64,
	gradients []float64,
	learningRate float64,
) []float64 {
	results := make([]float64, len(inputs))

	for i, neuron := range l.Neurons {
		dw, db, dx := neuron.Backward(inputs, gradients[i])

		for j := range dw {
			neuron.Weights[j] -= learningRate * dw[j]
		}

		neuron.Bias -= learningRate * db

		for j := range dx {
			results[j] += dx[j]
		}
	}

	return results
}

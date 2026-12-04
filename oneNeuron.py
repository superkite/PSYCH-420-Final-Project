import matplotlib.pyplot as plt
import numpy as np
import nengo
from nengo.utils.matplotlib import rasterplot

model = nengo.Network(label='A single neuron model')
with model:
    # Makes our single neuron
    neuron = nengo.Ensemble(n_neurons=1, dimensions=1)
    # Makes a cosine function that oscillates at 8 Hz
    cos = nengo.Node(lambda t: np.cos(8 * t))
    # Connects the cosine function to the neuron
    nengo.Connection(cos, neuron)
    # The original input
    cos_probe = nengo.Probe(cos)
    # Spikes filtered by a 10ms post-synaptic filter
    filtered = nengo.Probe(neuron, synapse=0.01)

# Run the simulation for 1 second
with nengo.Simulator(model) as sim:
    sim.run(1.0)

# Plot the decoded output of the ensemble
plt.figure()
plt.plot(sim.trange(), sim.data[filtered])
plt.plot(sim.trange(), sim.data[cos_probe])
plt.xlim(0, 1)
plt.xlabel("Time (s)")
plt.ylabel("Output")
plt.show()
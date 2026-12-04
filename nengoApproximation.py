import nengo
import numpy as np
import matplotlib.pyplot as plt

model = nengo.Network()
with model:
    # Create a sine wave input
    stim = nengo.Node(lambda t: np.sin(3 * t))
    # Create a hidden layer of LIF neurons
    hidden = nengo.Ensemble(
        n_neurons=200,
        dimensions=1,
        neuron_type=nengo.LIF()
    )
    # Create an output layer of LIF neurons
    output = nengo.Ensemble(
        n_neurons=100,
        dimensions=1,
        neuron_type=nengo.LIF()
    )
    # Connect the input to the hidden layer
    nengo.Connection(stim, hidden)
    # Approximate square function
    nengo.Connection(hidden, output, function=lambda x: x[0]**2)
    # Probes to record data
    probe_in = nengo.Probe(stim)
    probe_out = nengo.Probe(output, synapse=0.02)
# Run the simulation
with nengo.Simulator(model) as sim:
    sim.run(5)
# Plot the results
t = sim.trange()
plt.plot(t, sim.data[probe_in]**2, label="Desired x²")
plt.plot(t, sim.data[probe_out], label="Network Output")
plt.legend()
plt.xlabel("Time (s)")
plt.ylabel("Value")
plt.title("Spiking Neural Network Computing x²")
plt.show()
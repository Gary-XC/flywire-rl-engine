### PyTorch for GNN

When building a neural network based on biological connectome(the complete map of the neural connection in an organism's brain or the wiring diagram), standard layers like `torch.nn`, `torch.nn.functional` and CNNs are not enough. Instead the brain has to be thought of as a directed graph, which can be achieved by modeling the brain of the fruit fly as a Graph Recurrent Neural Network (GRNN - a type of Neural Network that is modeled after the human brain's memory-based learning process)
- in a GRNN:
    - neurons are nodes
    - synapses are edges
    - the game state is processed dynamically over time through restricted message passing


We need to use `torch_geometric` to build a neural network based on the neuron-by-neuron map of the fruit fly’s nervous system. 
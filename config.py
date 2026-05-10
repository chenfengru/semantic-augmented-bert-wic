class Config:
    model_name = "bert-base-uncased"
    max_len = 128
    batch_size = 16
    lr = 1e-5
    epochs = 5
    num_classes = 2

    bert_model_path = "bert-base-uncased"

    # --- Experiment Toggles ---
    # Set this to false to run "Lattice",or just change in you code
    use_lattice = False

    # --- Lattice Specific  ---
    lattice_dim = 64  # we can vary this: 32, 64, 128
    num_concepts = 50  # Number of concepts to extract from the lattice

    # --- Fusion Strategy  ---
    fusion_strategy = "concat"

    # Hidden size for BERT-base is 768
    bert_hidden_dim = 768
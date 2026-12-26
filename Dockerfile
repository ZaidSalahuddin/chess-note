# Trains the piece classifier on the CPU, then stops
#
# build: docker build -t chess-note .
# run:   docker run --name chess-note -v "${PWD}/training:/app/training" chess-note

# official CPU image with TensorFlow and Jupyter already installed
FROM tensorflow/tensorflow:2.22.1-jupyter

# the notebook looks for the tiles in "tiles", so it has to start from this folder
WORKDIR /app/training

# the training folder is not copied in, it is shared with -v when the container starts
# that way the trained model ends up in the real folder and not inside the container

# runs every cell and saves a copy with the results as trained.ipynb
# timeout=-1 means a cell can take as long as it needs
CMD ["jupyter", "nbconvert", "--to", "notebook", "--execute", "pieceIdentification.ipynb", \
     "--output", "trained.ipynb", \
     "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3"]

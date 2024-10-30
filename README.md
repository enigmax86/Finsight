# Multi Agentic RAG Pipeline - Pathway High Prep - Bombay76

## Project Structure

### Experiments

You can add any experiments that you are doing in this directory which can be referenced later on

### bombay76

This is our main package and this is where the final code will live

... TODO :)

## Running Locally

1. Copy the `.env.example` file to `.env` and fill the necessary environment variables.
1. Run the _Pathway Vector Store_ using `python -m bombay76.vector_store`
1. In another terminal, run `python main.py`

## Installing Dependencies

If you have an NVIDIA GPU, then you can simply install the dependencies using `pip install -r requirements.txt`
If you don't have one, you can instead install the smaller set of dependencies using `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` which will not install the unnecessary CUDA deps.

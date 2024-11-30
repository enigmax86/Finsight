#!/bin/bash

# Activate virtual environment
source venv/bin/activate 
echo "Virtual environment activated."

# Set Git credentials
git config --global credential.helper store
echo "Git credential helper set to store."

# Set Git username and password
git config --global user.name "ary1002" 
git config --global user.email "ag.aryan1002@gmail.com" 
#pass word : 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
echo "Git username and email configured."

echo "Setup complete. You are ready to go!"

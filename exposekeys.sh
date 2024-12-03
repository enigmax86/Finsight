#!/bin/bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY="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"
export LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
export LANGCHAIN_PROJECT="Merged_eval"
echo "Checking exposed keys"
echo $LANGCHAIN_TRACING_V2
echo $LANGCHAIN_API_KEY
echo $LANGCHAIN_ENDPOINT
echo $LANGCHAIN_PROJECT
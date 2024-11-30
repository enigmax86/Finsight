export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY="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"
# export LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
export LANGCHAIN_ENDPOINT="http://192.168.156.15:8000/"
export LANGCHAIN_PROJECT="Merged_eval"

echo "Checking exposed keys"
echo $LANGCHAIN_TRACING_V2
echo $LANGCHAIN_API_KEY
echo $LANGCHAIN_ENDPOINT
echo $LANGCHAIN_PROJECT
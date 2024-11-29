export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=""
export LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
# export LANGCHAIN_ENDPOINT="http://192.168.156.15:8000/"
export LANGCHAIN_PROJECT="Merged_eval"

echo "Checking exposed keys"
echo $LANGCHAIN_TRACING_V2
echo $LANGCHAIN_API_KEY
echo $LANGCHAIN_ENDPOINT
echo $LANGCHAIN_PROJECT
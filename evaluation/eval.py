from dotenv import load_dotenv
load_dotenv()

from typing import List, Callable, Dict, Set,Optional

from langsmith import Client
from langsmith.evaluation import evaluate

from functools import partial
import config
from langsmith.schemas import Example, Run
from abc import ABC, abstractmethod

# from pydantic import BaseModel

config.VECTOR_STORE_HOST = 5000
class BaseEvaluator(): #BaseModel):
    """Base class for evaluators, including support for Langsmith default evaluators."""
    
    def info(self) -> Dict[str, str]:
        """Returns information about the evaluator."""
        return {"name": self.__class__.__name__}
    
    def evaluate(self,run:Run,example:Example):
        """Default evaluation method, can be overridden by subclasses."""
        pass
##

def evaluateEndToEnd(
    experiment_name:str,
    workflow,
    dataset_name:str,
    evaluators:List[BaseEvaluator]|BaseEvaluator,
    workflow_name:Optional[str]=None,   
    metadata:Optional[Dict[str,str]]=None,
    dataset_reps:int=1
):
    if not workflow_name:
        workflow_name = workflow.__class__.__name__
    if not isinstance(evaluators,list):
        evaluators = [evaluators]
    client = Client()
    dataset = client.read_dataset(dataset_name=dataset_name)
    
    if dataset.example_count<100:
        subset_size = 50
        experiment_results = evaluate(
            workflow.invoke,
            data=client.list_examples(dataset_name=dataset_name,limit=subset_size),
            evaluators=[ev.evaluate for ev in evaluators],
            max_concurrency=1,
            experiment_prefix=f"{experiment_name}-{workflow_name}-{dataset_name}",
            metadata= {
                "evaluators" : [ev.info for ev in evaluators]
            }|metadata,
            num_repetitions=dataset_reps*round(dataset.example_count/subset_size)
        )
        
        return experiment_results
    
    subset_size = 50
    latency_experiment_results = evaluate(
        workflow.invoke,
        data=client.list_examples(dataset_name=dataset_name,limit=subset_size),
        evaluators=[ev.evaluate for ev in evaluators],
        max_concurrency=4,
        experiment_prefix=f"{experiment_name}-latency-{workflow_name}-{dataset_name}",
        metadata= {
            "evaluators" : [ev.info for ev in evaluators]
        }|metadata,
        num_repetitions=dataset_reps
    )
    all_experiment_results = evaluate(
        workflow.invoke,
        data=dataset_name,
        evaluators=[ev.evaluate for ev in evaluators],
        max_concurrency=config.EVAL_QUERY_BATCH_SIZE,
        experiment_prefix=f"{experiment_name}-metrics-{workflow_name}-{dataset_name}",
        metadata= {
            "evaluators" : [ev.info for ev in evaluators]
        }|metadata,
        num_repetitions=dataset_reps
    )
    
    return latency_experiment_results,all_experiment_results
    

#### Some Evaluators ###

from langsmith.evaluation import LangChainStringEvaluator
from langsmith.evaluation.llm_evaluator import CategoricalScoreConfig, LLMEvaluator,ContinuousScoreConfig
from langchain import hub

class BaseLLMJudge(BaseEvaluator):
    # evaluator: Callable
    def evaluate(self,run:Run,example:Example):
        return self.evaluator.evaluate_run(run,example)
    ## add other things

#@issue this prompt has a different map for run/example than our data
# class cot_qaEvaluator(BaseLLMJudge, ): #BaseModel):
#     def __init__(self):
#         self.evaluator = LangChainStringEvaluator("cot_qa")

class LLMEvaluatorCustom(BaseLLMJudge, ): #BaseModel):
    def __init__(self,prompt_template,score_config,map_variables,model_name):
        self.evaluator = LLMEvaluator(prompt_template=prompt_template,score_config=score_config,map_variables=map_variables,model_name=model_name)

## get the correct config
def binary_scoring(key:str,desc:str): 
    return ContinuousScoreConfig(key=key,min=0,max=1, description=desc,include_explanation=True)

class LLMCorrectnessBin(LLMEvaluatorCustom):
    """
    Checks the correctness of the answer with respect to the reference answer
    Does binary scoring 0-1
    """
    def __init__(self,model_name="gpt-4o"):
        prompt = hub.pull("answer-correctness-binary") # make them point to our private engineered prompts
        ## prompt variables
            
        map_variables = lambda run,example: {
            "question": example.inputs["question"],
            "correct_answer": example.outputs["answer"],
            "student_answer": run.outputs["answer"]
        }
        
        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(self.__class__.__name__,desc="Correctness of the answer with respect to the reference answer. 1 if correct, 0 if incorrect."),
            map_variables=map_variables,
            model_name=model_name)
        
class LLMCorrectnessGrade(LLMEvaluatorCustom):
    """
    Checks the correctness of the answer with respect to the reference answer
    Does 0-3 scoring
    """
    def __init__(self,model_name="gpt-4o"):
        prompt = hub.pull("answer-correctness-4scale") # make them point to our private engineered prompts
        ## prompt variables
            
        map_variables = lambda run,example: {
            "question": example.inputs["question"],
            "correct_answer": example.outputs["answer"],
            "student_answer": run.outputs["answer"]
        }
        
        super().__init__(
            prompt_template=prompt.messages,
            score_config=ContinuousScoreConfig(key=self.__class__.__name__,min=0,max=3, description="Correctness of the answer with respect to the reference answer. Integer upto 3 if correct, 0 if incorrect.",include_explanation=True),
            map_variables=map_variables,
            model_name=model_name)

class LLMHelpfullnessBin(LLMEvaluatorCustom):
    """
    Evaluates the helpfulness of the answer
    does not require the correct answer
    
    Scores binary 0-1
    """
    def __init__(self,model_name="gpt-4o"):
        prompt = hub.pull("answer-helpfullness-metric-binary")
        map_variables = lambda run,example: {
            "input.question": example.inputs["question"],
            "output": run.outputs["answer"]
        }
        
        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(self.__class__.__name__,desc="Helpfulness of the answer. 1 if helpful, 0 if not helpful."),
            map_variables=map_variables,
            model_name=model_name)
 
class LLMUsefullnessBin(LLMEvaluatorCustom):
    """
    Evaluates the usefulness of the answer
    does not require the correct answer
    
    Scores binary 0-1
    """
    def __init__(self,model_name="gpt-4o"):
        prompt = hub.pull("answer-usefulness-binary") # make them point to our private engineered prompts
        map_variables = lambda run,example: {
            "question": example.inputs["question"],
            "answer": run.outputs["answer"]
        }
        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(self.__class__.__name__,desc="Usefulness of the answer. 1 if useful, 0 if not useful."),
            map_variables=map_variables,
            model_name=model_name)
        
## Prompt Engineering TODO
## Create more LLMJudge evaluators from langsmith hub, or our own

## RAG Evaluators
import ragas
from ragas.metrics.base import SingleTurnMetric,MultiTurnMetric
from ragas import SingleTurnSample,MultiTurnSample

RagasBaseMetric = SingleTurnMetric | MultiTurnMetric
RagasBaseSample = SingleTurnSample | MultiTurnSample

## Wrapper for RAGA evaluators
class RAGASEvaluator(BaseEvaluator):
    def __init__(self,metric:RagasBaseMetric):
        super().__init__()
        self.metric = metric
        
    @abstractmethod
    def convert_to_ragas_sample(self, run: Run, example: Example) -> RagasBaseSample:
        pass
    
    def info(self) -> Dict[str, str]:
        return {"name":self.__class__.__name__,"metric": self.metric.name}       
    
    def _evaluate(self,run:Run,example:Example):
        sample = self.convert_to_ragas_sample(run,example)
        if isinstance(self.metric,MultiTurnMetric):
            score = self.metric.multi_turn_score(sample)
        elif isinstance(self.metric,SingleTurnMetric):
            score = self.metric.single_turn_score(sample)
        return {"key":self.metric.name,
                 "score": score}

def to_single_turn_sample(run:Run,example:Example) -> SingleTurnSample:
    return SingleTurnSample(
        user_input = example.inputs["question"],
        reference = example.outputs["answer"],
        response = run.outputs["answer"],
        retrieved_contexts=example.inputs.get("context",[]),
    )

## TODO: complete the function, or use it for different types.
def to_multi_turn_sample(run:Run,example:Example) -> MultiTurnSample:
    ## define things like AiMessage etc
    conversation = []
    return MultiTurnSample(
        user_input=conversation,
        reference=example.inputs["question"]
    )   
    
class EvalSimpleRAG(RAGASEvaluator):
    def __init__(self,metric:RagasBaseMetric):
        super().__init__(metric)
        
    def convert_to_ragas_sample(self, run: Run, example: Example) -> RagasBaseSample:
        return to_single_turn_sample(run,example)
    
    ## TODO: make this handle multiple generations, and generations anywhere in the tree
    def evaluate(self,run:Run,example:Example):
        rag_generation_run = next(list_runs(run, "generate_answer"))
        return self._evaluate(rag_generation_run,example)

## generator to list runs of that instance. Assumes no nested runs of name
def list_runs(run:Run,name:str):
    for child_run in run.child_runs:
        if child_run.name == name:
            yield child_run 
        else:
            yield from list_runs(child_run,name)

## Evaluators for short entity/objective answers

## Idea based on 'objective evaluation', will have to experiment more as can go very wrong for large responses. 
# These are not good evaluators for end to end as our answers are more verbose.

## uncomment this if below is needed
# from spacy import load
# nlp = load("en_core_web_sm")

precision_set = lambda true_entities, predicted_entities: len(true_entities & predicted_entities) / (len(predicted_entities) + 10e-8)
recall_set = lambda true_entities, predicted_entities: len(true_entities & predicted_entities) / (len(true_entities) + 10e-8)

def f1_score(true_entities, predicted_entities):
    precision = precision_set(true_entities, predicted_entities)
    recall = recall_set(true_entities, predicted_entities)
    return 2 * (precision * recall) / (precision + recall + 10e-8)

def spacy_entity_extractor(text: str) -> Set[str]:
    doc = nlp(text)
    return set([ent.text for ent in doc.ents])

class EntityExtractionEvaluator(BaseEvaluator):
    
    def evaluate(self, run:Run, example:Example) -> Dict[str, float]:
        true_entities = spacy_entity_extractor(example.outputs["answer"])
        predicted_entities = spacy_entity_extractor(run.outputs["answer"])

        score = self.score_func(true_entities, predicted_entities)

        return {
            "key" : self.__class__.__name__,
            "score" : score
        }

class EntityPrecision(EntityExtractionEvaluator, ): #BaseModel):
    def __init__(self):
        self.score_func = precision_set
class EntityRecall(EntityExtractionEvaluator, ): #BaseModel):
    def __init__(self):
        self.score_func = recall_set
class EntityF1(EntityExtractionEvaluator, ): #BaseModel):
    def __init__(self):
        self.score_func = f1_score
        
if __name__=="__main__":
    
    experiment = "end2end"
    indexer = "unstructured"
    
    from workflows import naive_rag,final_workflow
    # evaluateEndToEnd(
    #     experiment_name=experiment,
    #     workflow=with_doc_relevance,
    #     workflow_name=f"RAG_doc_rel-{indexer}",
    #     dataset_name="intra-company-",
    #     # evaluators=[cot_qaEvaluator(),EntityPrecision()]
    #     evaluators=[LLMCorrectnessGrade(),LLMCorrectnessBin(),LLMHelpfullnessBin(),LLMUsefullnessBin()],
    #     metadata={"indexer":indexer},
    #     dataset_reps=2
    # )
    # evaluateEndToEnd(
    #     experiment_name=experiment,
    #     workflow=NaiveRAG,
    #     workflow_name=f"NaiveRAG-{indexer}",
    #     dataset_name="indexing-intra-merged-01",
    #     # evaluators=[cot_qaEvaluator(),EntityPrecision()]
    #     evaluators=[LLMCorrectnessGrade(),LLMCorrectnessBin(),LLMHelpfullnessBin(),LLMUsefullnessBin()],
    #     metadata={"indexer":indexer},
    #     dataset_reps=2
    # )
    for dataset in ["intra-company-merged-green","intra-company-merged-red",
                    # "intra-company-merged-01"
                    ]:
        for name,workflow in (("NaiveRAG",naive_rag),("v2-DocRelMEx",final_workflow)):
            evaluateEndToEnd(
                experiment_name=experiment,
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                
                # evaluators=[cot_qaEvaluator(),EntityPrecision()]
                evaluators=[LLMCorrectnessGrade(),LLMCorrectnessBin(),LLMHelpfullnessBin()],
                metadata={"indexer":indexer},
                dataset_reps=1
            )
    
    
    
    
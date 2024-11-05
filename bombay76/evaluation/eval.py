from typing import List, Callable, Dict, Set,Optional

from langsmith import Client
from langsmith.evaluation import evaluate

from functools import partial

# from pydantic import BaseModel


class BaseEvaluator(): #BaseModel):
    """Base class for evaluators, including support for Langsmith default evaluators."""
    
    def info(self) -> Dict[str, str]:
        """Returns information about the evaluator."""
        return {"name": self.__class__.__name__}
    
    def evaluate(self, input_data: Dict[str, str]) -> Dict[str, str]:
        """Default evaluation method, can be overridden by subclasses."""
        pass
##

def evaluateEndToEnd(
    workflow,
    dataset_name:str,
    evaluators:List[BaseEvaluator]|BaseEvaluator,
    workflow_name:Optional[str]=None,   
):
    if not workflow_name:
        workflow_name = workflow.__class__.__name__
    if not isinstance(evaluators,list):
        evaluators = [evaluators]
    client = Client()
    dataset = client.read_dataset(dataset_name=dataset_name)
    
    
    
    experiment_results = evaluate(
        workflow.invoke,
        data=dataset_name,
        evaluators=[ev.evaluate for ev in evaluators],
        experiment_prefix=f"end2end-{workflow_name}-{dataset_name}",
        metadata= {
            "evaluators" : [ev.info for ev in evaluators]
        }
    )
    
    return experiment_results
    

#### Some Evaluators ###

from langsmith.evaluation import LangChainStringEvaluator
from langsmith.evaluation.llm_evaluator import CategoricalScoreConfig, LLMEvaluator,ContinuousScoreConfig
from langsmith.schemas import Example, Run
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
        prompt = hub.pull("langchain-ai/rag-answer-vs-reference") # make them point to our private engineered prompts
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
        prompt = hub.pull("rlm/rag-answer-vs-reference") # make them point to our private engineered prompts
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
        prompt = hub.pull("rlm/rag-answer-helpfulness:45243e03") # make them point to our private engineered prompts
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
        prompt = hub.pull("yanmachx/rag-answer-usefulness") # make them point to our private engineered prompts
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
# import ragas ## wrappers over ragas @saketh can check this out for some componentwise evals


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
    from ..workflows import NaiveRAG,RAG_QD_v2
    evaluateEndToEnd(
        workflow=NaiveRAG,
        workflow_name="NaiveRAG",
        dataset_name="test-AG-25Q",
        # evaluators=[cot_qaEvaluator(),EntityPrecision()]
        evaluators=[LLMCorrectnessGrade(),LLMCorrectnessBin(),LLMHelpfullnessBin(),LLMUsefullnessBin()]
    )
    
    evaluateEndToEnd(
        workflow=RAG_QD_v2,
        workflow_name="RAG_QD_v2",
        dataset_name="test-AG-25Q",
        evaluators=[LLMCorrectnessGrade(),LLMCorrectnessBin(),LLMHelpfullnessBin(),LLMUsefullnessBin()]
    )
    
    
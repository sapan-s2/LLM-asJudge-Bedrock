import boto3
import json
from typing import List, Dict, Any
from quality_evaluator import QualityEvaluator
from factual_verifier import FactualVerifier 
import logging

logging.basicConfig(
    level=logging.INFO,  # Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format="%(asctime)s - %(levelname)s - %(message)s"
)
class ModelComparisonFramework:
    """Class for comparing different foundation models"""

    def __init__(self):
        """Initialize the model comparison framework"""
        self.bedrock_runtime = boto3.client('bedrock-runtime')
        self.quality_evaluator = QualityEvaluator()
        self.factual_verifier = FactualVerifier()

        # Define available models
        self.available_models = {
            "claude-instant": "anthropic.claude-instant-v1",
            "claude-v2": "anthropic.claude-v2",
            "claude-3-sonnet": "anthropic.claude-3-sonnet-20240229-v1:0",
            "titan-text": "amazon.titan-text-express-v1"
        }

    def compare_models(self, query: str, models_to_compare: List[str], reference_info: str = None) -> Dict[str, Any]:
        """
        Compare multiple models on the same query.

        Args:
            query: The user query
            models_to_compare: List of model names to compare
            reference_info: Optional reference information for factual verification

        Returns:
            Dictionary with comparison results
        """
        try:
            # Validate models
            valid_models = [
                {"name": model_name, "id": self.available_models[model_name]}
                for model_name in models_to_compare if model_name in self.available_models
            ]

            if not valid_models:
                return {"error": "No valid models to compare", "query": query}

            # Get responses from each model
            model_responses = {}
            for model in valid_models:
                response = self._get_model_response(query, model["id"])
                model_responses[model["name"]] = {"response": response}
                logging.debug(model_responses)

            # Evaluate each response
            evaluation_results = {}
            for model_name, response_data in model_responses.items():
                quality_results = self.quality_evaluator.evaluate_response(
                    query, response_data["response"], reference_info
                )
                factual_results = None
                if reference_info:
                    factual_results = self.factual_verifier.verify_facts(
                        response_data["response"], reference_info
                    )
                evaluation_results[model_name] = {
                    "quality_evaluation": quality_results,
                    "factual_verification": factual_results,
                    "response_data": response_data
                }
            logging.info(evaluation_results)
            return evaluation_results
        except Exception as e:
            print(f"Error comparing models: {e}")
            return {"error": str(e), "query": query}

    def _get_model_response(self, query: str, model_id: str) -> str:
        """Get response from a specific model"""
        try:
            if "anthropic" in model_id:
                request_body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 1000,
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": str(query)}]
                }
            elif "amazon.titan" in model_id:
                request_body = {
                    "inputText": str(query),
                    "textGenerationConfig": {
                        "maxTokenCount": 1000,
                        "temperature": 0.7
                    }
                }
            else:
                request_body = {"prompt": str(query), "max_tokens_to_sample": 1000, "temperature": 0.7}
            
            # Log the request body
            logging.debug("Request body for model %s: %s", model_id, json.dumps(request_body, indent=2))
            response = self.bedrock_runtime.invoke_model(
                modelId=model_id,
                body=json.dumps(request_body)
            )
            
            # Log the raw response
            logging.debug("Raw response: %s", response)

            # Read and parse the response body
            raw_body = response["body"].read()
            if not raw_body:
                logging.error("Empty response body received.")
                return "No response body found"
            
            response_body = json.loads(raw_body.decode("utf-8"))  # Decode and parse JSON
            logging.debug("Parsed response body: %s", response_body)
            
            if "anthropic" in model_id:
                return response_body['content'][0]['text']
            elif "amazon.titan" in model_id:
                return response_body['results'][0]['outputText']
            else:
                return response_body['completion']
        except Exception as e:
            print(f"Error getting response from model {model_id}: {e}")
            return f"Error: Failed to get response from model {model_id}. {str(e)}"
        
if __name__ == "__main__":
    
    comparator = ModelComparisonFramework()
    models_to_compare = [ "titan-text", "claude-3-sonnet"]
    
    test_queries = ["What is the capital of France?"]
    comparison_results = comparator.compare_models(test_queries,models_to_compare, "Paris is the capital of France.")   
    
    
    
        
    
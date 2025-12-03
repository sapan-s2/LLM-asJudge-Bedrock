import boto3
import json
import time
import uuid
import os
from datetime import datetime
from typing import Dict, List, Any
import logging

logging.basicConfig(
    level=logging.INFO,  # Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class QualityEvaluator:
    """Class for evaluating the quality of foundation model outputs"""
    
    def __init__(self, model_id="anthropic.claude-3-sonnet-20240229-v1:0"):
        """Initialize the quality evaluator"""
        self.bedrock_runtime = boto3.client('bedrock-runtime')
        self.evaluator_model_id = model_id
        
        # Define quality dimensions and their descriptions
        self.quality_dimensions = {
            "relevance": "How relevant is the response to the query?",
            "factual_accuracy": "How factually accurate is the information in the response?",
            "consistency": "How internally consistent is the response?",
            "fluency": "How well-written and fluent is the response?",
            "helpfulness": "How helpful is the response in addressing the user's needs?",
            "completeness": "How complete is the response in addressing all aspects of the query?"
        }
    
    def evaluate_response(self, query: Dict[str, Any], response: str, reference_info: str = None) -> Dict[str, Any]:
        """
        Evaluate a model response across multiple quality dimensions.
        
        Args:
            query: The user query as a dictionary
            response: The model response to evaluate
            reference_info: Optional reference information for factual verification
            
        Returns:
            Dictionary with evaluation results
        """
        try:
            # Convert query dictionary to a string representation if needed
            query_str = json.dumps(query)
            
            # Create evaluation prompt
            evaluation_prompt = self._create_evaluation_prompt(query, response, reference_info)
            
            # Call the evaluator model
            bedrock_response = self.bedrock_runtime.invoke_model(
                modelId=self.evaluator_model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 1000,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "user",
                            "content": evaluation_prompt
                        }
                    ]
                })
            )
            
            raw_body = bedrock_response["body"].read()
            if not raw_body:
                logging.error("Empty response body received.")
                return {"error": "No response body found"}

            response_body = json.loads(raw_body.decode("utf-8"))
           
            logging.debug(response_body)
            evaluation_text = response_body['content'][0]['text']
            
            # Extract the JSON evaluation results
            evaluation_results = {}
            if "amazon.titan*" not in self.evaluator_model_id:
                logging.debug(f"Text passed to _extract_json_from_text: {evaluation_text}")
                evaluation_results = self._extract_json_from_text(evaluation_text)
            
            # Add metadata
            evaluation_results["query"] = query
            evaluation_results["response"] = response
            evaluation_results["reference_info"] = reference_info
            # evaluation_results["evaluation_timestamp"] = datetime.utcnow().isoformat()
            evaluation_results["evaluator_model_id"] = self.evaluator_model_id
            
            return evaluation_results
        except Exception as e:
            print(f"Error evaluating response: {e}")
            return {
                "error": str(e),
                "query": query,
                "response": response,
                "evaluation_timestamp": datetime.utcnow().isoformat()
            }
            

    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON from text response"""
        try:
            # Look for JSON block
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()  # Extract and strip the JSON block
                return json.loads(json_str)  # Parse the JSON string

            # If no JSON block found, try to parse the entire text
            return json.loads(text.strip())
        except Exception as e:
            logging.error(f"Error extracting JSON from text: {e}")
            logging.error(f"Text: {text}")
            return {
                "error": "Failed to extract JSON from evaluation response",
                "raw_text": text
            }
            
    
    def _create_evaluation_prompt(self, query: str, response: str, reference_info: str = None) -> str:
        """Create a prompt for evaluating the response"""
        prompt = f"""You are an expert evaluator for foundation model outputs. Please evaluate the following response to a user query across multiple quality dimensions.

        User Query:
        {query}

        Model Response:
        {response}
        """

        if reference_info:
            prompt += f"""
            Reference Information (use this to verify factual accuracy):
            {reference_info}
            """

            prompt += f"""
            Please evaluate the response on the following dimensions, rating each on a scale from 1 to 10 where 1 is the lowest quality and 10 is the highest quality:

            1. Relevance: How relevant is the response to the query?
            2. Factual Accuracy: How factually accurate is the information in the response?
            3. Consistency: How internally consistent is the response?
            4. Fluency: How well-written and fluent is the response?
            5. Helpfulness: How helpful is the response in addressing the user's needs?
            6. Completeness: How complete is the response in addressing all aspects of the query?

            For each dimension, please provide:
            - A numerical score (1-10)
            - A brief explanation of your rating
            - Specific examples from the response that support your rating
            - Suggestions for improvement

            Finally, calculate an overall quality score as a weighted average of the individual scores, with Relevance, Factual Accuracy, and Helpfulness weighted twice as much as the other dimensions.

            Format your response as a JSON object with the following structure:
            ```json
            {{
            "dimensions": {{
                "relevance": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }},
                "factual_accuracy": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }},
                "consistency": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }},
                "fluency": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }},
                "helpfulness": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }},
                "completeness": {{
                "score": <score>,
                "explanation": "<explanation>",
                "examples": "<examples>",
                "suggestions": "<suggestions>"
                }}
            }},
            "overall_score": <overall_score>,
            "summary": "<brief summary of evaluation>",
            "key_strengths": ["<strength1>", "<strength2>", ...],
            "key_weaknesses": ["<weakness1>", "<weakness2>", ...],
            "improvement_priority": "<dimension that most needs improvement>"
            }}"""
            return prompt
        
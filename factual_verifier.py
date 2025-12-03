import boto3
import json
from datetime import datetime
from typing import Dict, Any


class FactualVerifier:
    """Class for verifying factual accuracy of foundation model outputs"""

    def __init__(self, model_id="anthropic.claude-3-sonnet-20240229-v1:0"):
        """Initialize the factual verifier"""
        self.bedrock_runtime = boto3.client('bedrock-runtime')
        self.verifier_model_id = model_id

    def verify_facts(self, response: str, reference_info: str) -> Dict[str, Any]:
        """
        Verify factual claims in a response against reference information.

        Args:
            response: The model response to verify
            reference_info: Reference information for verification

        Returns:
            Dictionary with verification results
        """
        try:
            # Create verification prompt
            verification_prompt = self._create_verification_prompt(response, reference_info)

            # Call the verifier model
            bedrock_response = self.bedrock_runtime.invoke_model(
                modelId=self.verifier_model_id,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 1000,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "user",
                            "content": verification_prompt
                        }
                    ]
                })
            )

            # Parse the response
            response_body = json.loads(bedrock_response['body'].read())
            verification_text = response_body['content'][0]['text']

            # Extract the JSON verification results
            verification_results = self._extract_json_from_text(verification_text)

            # Add metadata
            verification_results["response"] = response
            verification_results["reference_info"] = reference_info
            verification_results["verification_timestamp"] = datetime.utcnow().isoformat()
            verification_results["verifier_model_id"] = self.verifier_model_id

            return verification_results
        except Exception as e:
            print(f"Error verifying facts: {e}")
            return {
                "error": str(e),
                "response": response,
                "verification_timestamp": datetime.utcnow().isoformat()
            }

    def _create_verification_prompt(self, response: str, reference_info: str) -> str:
        """Create a prompt for verifying factual claims"""
        prompt = f"""You are an expert fact-checker. Please verify the factual claims in the following text against the provided reference information.

Text to verify:
{response}

Reference Information:
{reference_info}

Please analyze the text and identify all factual claims. For each claim, determine if it is:
1. Supported by the reference information
2. Contradicted by the reference information
3. Not mentioned in the reference information

Format your response as a JSON object with the following structure:
```json
{{
  "claims": [
    {{
      "claim": "<exact claim from the text>",
      "status": "<supported|contradicted|not_mentioned>",
      "explanation": "<brief explanation>",
      "reference": "<relevant portion of reference info, if any>"
    }},
    ...
  ],
  "summary": {{
    "total_claims": <number>,
    "supported_claims": <number>,
    "contradicted_claims": <number>,
    "unverified_claims": <number>,
    "accuracy_score": <percentage of supported claims out of total verifiable claims>,
    "hallucination_score": <percentage of contradicted claims out of total verifiable claims>
  }},
  "overall_assessment": "<brief assessment of the overall factual accuracy>"
}}
Provide only the JSON response without any additional text."""
        return prompt

    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON from text response"""
        try:
            # Look for JSON block
            import re
            json_match = re.search(r'```json(.*?)```', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
                return json.loads(json_str)

            # If no JSON block found, try to parse the entire text
            return json.loads(text)
        except Exception as e:
            print(f"Error extracting JSON from text: {e}")
            print(f"Text: {text}")
            return {
                "error": "Failed to extract JSON from verification response",
                "raw_text": text
            }
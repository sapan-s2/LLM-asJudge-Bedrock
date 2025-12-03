import unittest
from unittest.mock import patch, MagicMock
from model_comparison import ModelComparisonFramework

class TestModelComparisonFramework(unittest.TestCase):
    def setUp(self):
        """Set up the test environment"""
        self.framework = ModelComparisonFramework()
        self.query = "What is the capital of France?"
        self.models_to_compare = ["claude-instant", "titan-text"]
        self.reference_info = "The capital of France is Paris."

    @patch("model_comparison.boto3.client")
    def test_compare_models_valid_models(self, mock_boto_client):
        """Test compare_models with valid models"""
        # Mock the Bedrock runtime client
        mock_bedrock_runtime = MagicMock()
        mock_boto_client.return_value = mock_bedrock_runtime

        # Mock the responses for each model
        mock_bedrock_runtime.invoke_model.side_effect = [
            {"body": MagicMock(read=MagicMock(return_value='{"content": [{"text": "Paris"}]}'))},
            {"body": MagicMock(read=MagicMock(return_value='{"results": [{"outputText": "Paris"}]}'))}
        ]

        # Mock evaluators
        self.framework.quality_evaluator.evaluate_response = MagicMock(return_value={"score": 0.9})
        self.framework.factual_verifier.verify_facts = MagicMock(return_value={"verified": True})

        # Call the method
        results = self.framework.compare_models(self.query, self.models_to_compare, self.reference_info)

        # Assertions
        self.assertIn("claude-instant", results)
        self.assertIn("titan-text", results)
        self.assertEqual(results["claude-instant"]["quality_evaluation"]["score"], 0.9)
        self.assertTrue(results["claude-instant"]["factual_verification"]["verified"])
        self.assertEqual(results["titan-text"]["quality_evaluation"]["score"], 0.9)
        self.assertTrue(results["titan-text"]["factual_verification"]["verified"])

    def test_compare_models_invalid_models(self):
        """Test compare_models with invalid models"""
        invalid_models = ["invalid-model"]
        results = self.framework.compare_models(self.query, invalid_models)
        self.assertIn("error", results)
        self.assertEqual(results["error"], "No valid models to compare")

    @patch("model_comparison.boto3.client")
    def test_get_model_response_anthropic(self, mock_boto_client):
        """Test _get_model_response for an Anthropic model"""
        mock_bedrock_runtime = MagicMock()
        mock_boto_client.return_value = mock_bedrock_runtime
        mock_bedrock_runtime.invoke_model.return_value = {
            "body": MagicMock(read=MagicMock(return_value='{"content": [{"text": "Paris"}]}'))
        }

        response = self.framework._get_model_response(self.query, "anthropic.claude-instant-v1")
        self.assertEqual(response, "Paris")

    @patch("model_comparison.boto3.client")
    def test_get_model_response_titan(self, mock_boto_client):
        """Test _get_model_response for an Amazon Titan model"""
        mock_bedrock_runtime = MagicMock()
        mock_boto_client.return_value = mock_bedrock_runtime
        mock_bedrock_runtime.invoke_model.return_value = {
            "body": MagicMock(read=MagicMock(return_value='{"results": [{"outputText": "Paris"}]}'))
        }

        response = self.framework._get_model_response(self.query, "amazon.titan-text-express-v1")
        self.assertEqual(response, "Paris")

    @patch("model_comparison.boto3.client")
    def test_get_model_response_error(self, mock_boto_client):
        """Test _get_model_response with an error"""
        mock_bedrock_runtime = MagicMock()
        mock_boto_client.return_value = mock_bedrock_runtime
        mock_bedrock_runtime.invoke_model.side_effect = Exception("Test error")

        response = self.framework._get_model_response(self.query, "anthropic.claude-instant-v1")
        self.assertIn("Error: Failed to get response from model", response)
    
    def test_compare_two_models():
        framework = ModelComparisonFramework()
        query = "What are the benefits of using Amazon S3?"
        reference_info = """Amazon S3 features:
        - Durability: 99.999999999% (11 nines)
        - Availability: 99.99%
        - Storage classes: S3 Standard, S3 Intelligent-Tiering, S3 Standard-IA, S3 One Zone-IA, S3 Glacier, S3 Glacier Deep Archive"""
    
        models_to_compare = ["claude-3-sonnet", "titan-text"]
        results = framework.compare_models(query, models_to_compare, reference_info)
    
        assert "claude-3-sonnet" in results
        assert "titan-text" in results
        print(json.dumps(results, indent=2))
        
def test_invalid_model_name():
    framework = ModelComparisonFramework()
    query = "Explain the difference between S3 and EBS."
    models_to_compare = ["invalid-model"]
    results = framework.compare_models(query, models_to_compare)

    assert "error" in results
    assert results["error"] == "No valid models to compare"
    print(json.dumps(results, indent=2))
    
def test_factual_verification():
    verifier = FactualVerifier()
    response = """Amazon S3 provides 99.999999999% durability and 99.99% availability."""
    reference_info = """Amazon S3 features:
    - Durability: 99.999999999% (11 nines)
    - Availability: 99.99%"""

    results = verifier.verify_facts(response, reference_info)

    assert "claims" in results
    assert results["summary"]["total_claims"] > 0
    print(json.dumps(results, indent=2))
    
def test_quality_evaluation():
    evaluator = QualityEvaluator()
    query = "What are the key features of Amazon S3?"
    response = """Amazon S3 provides 99.999999999% durability and 99.99% availability."""
    reference_info = """Amazon S3 features:
    - Durability: 99.999999999% (11 nines)
    - Availability: 99.99%"""

    results = evaluator.evaluate_response(query, response, reference_info)

    assert "dimensions" in results
    assert results["overall_score"] > 0
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    unittest.main()
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()

_gemini_model = None


def get_secret(name):
    """Read deployment secrets without requiring Streamlit during local scripts."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name)
    except Exception:
        return None

def configure_gemini():
    """Configure Gemini API with error handling"""
    global _gemini_model
    try:
        api_key = get_secret("GEMINI_API_KEY")
        if not api_key:
            return None
        genai.configure(api_key=api_key)
        model_name = get_secret("GEMINI_MODEL") or "gemini-1.5-flash"
        _gemini_model = genai.GenerativeModel(model_name)
        return _gemini_model
    except Exception as e:
        print(f"Warning: Failed to configure Gemini: {e}")
        return None

def evaluate_answer(question, answer):
    """Evaluate interview answer using Gemini API with fallback"""
    model = configure_gemini()
    if model is None:
        return generate_mock_evaluation(question, answer)

    try:
        prompt = f"""
        You are a professional interview evaluator.

        Question: {question}
        Answer: {answer}

        Evaluate based on:
        - Correctness
        - Clarity
        - Confidence
        - Structure

        Provide output in this format:

        Score: (out of 10)
        Strengths:
        Weaknesses:
        Suggestions:
        """

        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        return generate_mock_evaluation(question, answer)

def generate_mock_evaluation(question, answer):
    """Generate mock evaluation when API is unavailable"""
    word_count = len(answer.split()) if answer else 0
    score = min(10, max(1, word_count // 10))  # Score based on word count

    return f"""Score: {score}/10

Strengths:
- Provided a {word_count}-word response
- Attempted to answer the question
- Showed willingness to participate

Areas to Improve:
- Add more specific details and examples
- Structure your answer with clear points
- Practice speaking more confidently

Tips:
- Use the STAR method (Situation, Task, Action, Result)
- Prepare examples from your experience
- Practice timing your responses (aim for 1-2 minutes)"""


# Test
if __name__ == "__main__":
    question = "What is Machine Learning?"
    answer = "Machine learning is a subset of AI that learns from data."

    result = evaluate_answer(question, answer)
    print(result)

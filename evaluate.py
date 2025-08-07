from datasets import Dataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall, context_relevancy
from ragas import evaluate
import pickle

# Load retriever
with open("retriever.pkl", "rb") as f:
    retriever = pickle.load(f)

# Hardcoded examples (or load from a CSV/json)
examples = [
    {
        "question": "What is autism spectrum disorder?",
        "ground_truth": "Autism spectrum disorder is a developmental disorder affecting communication and behavior.",
        "answer": "ASD is a developmental disorder affecting communication and behavior.",
        "contexts": [doc.page_content for doc in retriever.get_relevant_documents("What is autism spectrum disorder?")]
    },
]

dataset = Dataset.from_list(examples)

# Evaluate using RAGAS
result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        context_relevancy,
    ],
)

print(result.to_pandas())

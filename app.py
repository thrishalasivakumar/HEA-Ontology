# app.py
import sys
from pathlib import Path
import torch
from LLM_recommender.service import QARecommenderService

def main():
    print("LLaMA QA System \n")

    # Paths (resolved relative to project root)
    BASE_DIR = Path(__file__).parent
    MODEL_PATH = BASE_DIR / "LLM_recommender" / "llm_models" / "llama-2-7b-chat.Q4_K_M.gguf"
    KG_PATH = BASE_DIR / "outputs" / "hea_knowledge_graph.graphml"

    # Quick existence checks and helpful messages
    if not KG_PATH.exists():
        print(f"Knowledge graph not found at: {KG_PATH}")
        sys.exit(1)

    if not MODEL_PATH.exists():
        print(f"Model file not found at: {MODEL_PATH}")
        print("If you don't have the .gguf model locally, you can either download it into the path above,"
              " or update MODEL_PATH to point to your model. The app will continue but model loading may fail.")

    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    # Initialize QA service
    service = QARecommenderService(model_path=str(MODEL_PATH), kg_path=str(KG_PATH), device=device)

    print("✅ Model and Knowledge Graph loaded successfully!\n")

    # Interactive query loop
    while True:
        query = input("Enter your question (or type 'exit' to quit): ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Exiting. Goodbye!")
            break

        print("\n💡 Generating answer...\n")
        answer = service.answer_query(query)
        print(f"Answer: {answer}\n")
        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()  
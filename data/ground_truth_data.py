EVALUATION_QUESTIONS = [
    {
        "question": "What is RAG and what are its main components?",
        "ground_truth": "RAG (Retrieval-Augmented Generation) is a technique that enhances LLM responses by incorporating external knowledge. Its main components are: 1) Indexing Phase where documents are chunked and embedded into a vector database, 2) Retrieval Phase where the user query is embedded and similar chunks are retrieved, and 3) Generation Phase where the LLM generates an answer using the retrieved context."
    },
    {
        "question": "What is the difference between ChromaDB and Pinecone?",
        "ground_truth": "ChromaDB is an open-source vector database that is easy to use and great for prototyping, supporting local and cloud deployment with built-in metadata filtering. Pinecone is a fully managed, highly scalable vector database with low-latency queries even at billions of vectors and enterprise-grade security and compliance."
    },
    {
        "question": "Explain Chain-of-Thought prompting.",
        "ground_truth": "Chain-of-Thought (CoT) prompting is a technique that asks the model to show its reasoning step-by-step. It significantly improves performance on complex tasks. An example prompt might be 'Let's think step by step...'. This helps the model break down complex problems into manageable steps."
    },
    {
        "question": "What is RLHF and how does it work?",
        "ground_truth": "RLHF (Reinforcement Learning from Human Feedback) is a technique to align LLMs with human preferences. It involves three steps: 1) Supervised Fine-Tuning (SFT) on high-quality demonstrations, 2) Reward Model Training using human comparisons of outputs, and 3) PPO Optimization to maximize the reward while staying close to the original model using KL penalty."
    },
    {
        "question": "What are the RAGAS evaluation metrics for RAG systems?",
        "ground_truth": "RAGAS provides four main metrics: 1) Faithfulness - measures if the answer is grounded in the context, 2) Answer Relevancy - measures if the answer is relevant to the question, 3) Context Precision - measures if relevant documents are ranked higher, and 4) Context Recall - measures if the context contains all needed information."
    },
    {
        "question": "What is LoRA and why is it useful for fine-tuning?",
        "ground_truth": "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method that adds small trainable matrices to attention layers instead of updating all model parameters. It's useful because it requires significantly less compute resources than full fine-tuning and reduces the risk of catastrophic forgetting. QLoRA is a variant that uses quantization for even more reduced memory usage."
    },
    {
        "question": "What are the key components of an LLM agent?",
        "ground_truth": "LLM agent key components include: 1) Planning/Reasoning using patterns like ReAct (Reasoning + Acting), Chain-of-thought, or Tree-of-thought, 2) Tool Use through function calling for web search, code execution, API calls, and file operations, and 3) Memory including short-term (conversation history), long-term (vector stores), and working memory (scratchpads for intermediate results)."
    },
    {
        "question": "What are the different chunking strategies for RAG?",
        "ground_truth": "Chunking strategies include: 1) Fixed-Size Chunking by character or token count, 2) Recursive Character Splitting using hierarchy of separators, 3) Semantic Chunking using embeddings to find natural breakpoints, 4) Document-Structure Aware chunking using headers and sections, and 5) Agentic Chunking using LLM to determine optimal boundaries. Typical chunk sizes are 256-1024 tokens with 10-20% overlap."
    },
    {
        "question": "How many parameters does GPT-3 have?",
        "ground_truth": "GPT-3 has 175 billion parameters. GPT-4 is estimated to have over 1 trillion parameters."
    },
    {
        "question": "What is the ReAct pattern in LLM agents?",
        "ground_truth": "ReAct is an agent pattern that combines Reasoning + Acting in interleaved steps. It allows the agent to reason about what action to take, execute the action, observe the result, and then reason about the next step. This pattern helps agents complete multi-step tasks by alternating between thinking and doing."
    }
]

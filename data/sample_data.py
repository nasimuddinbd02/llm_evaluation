# Sample Documents - AI/ML Knowledge Base
SAMPLE_DOCUMENTS = [
    {
        "title": "Introduction to Large Language Models",
        "content": """
Large Language Models (LLMs) are a type of artificial intelligence model trained on vast amounts of text data 
to understand and generate human-like text. These models use transformer architecture, introduced in the 
seminal paper "Attention Is All You Need" by Vaswani et al. in 2017.

Key characteristics of LLMs include:
- Scale: LLMs typically have billions of parameters. GPT-3 has 175 billion parameters, while GPT-4 is 
  estimated to have over 1 trillion parameters.
- Pre-training: Models are first trained on large corpora of text using self-supervised learning, 
  typically next-token prediction.
- Fine-tuning: After pre-training, models can be fine-tuned on specific tasks or domains.
- Emergent Abilities: As models scale, they develop capabilities not explicitly trained for, such as 
  few-shot learning, chain-of-thought reasoning, and code generation.

Popular LLMs include GPT-4 (OpenAI), Claude (Anthropic), Gemini (Google), and Llama (Meta). 
Each has different strengths - Claude excels at nuanced reasoning and safety, GPT-4 at general 
capabilities, and Llama provides open-source flexibility.
        """
    },
    {
        "title": "Understanding RAG - Retrieval Augmented Generation",
        "content": """
Retrieval-Augmented Generation (RAG) is a technique that enhances LLM responses by incorporating 
external knowledge. Instead of relying solely on the model's parametric knowledge (what it learned 
during training), RAG retrieves relevant documents and uses them as context for generation.

The RAG pipeline consists of three main components:

1. Indexing Phase:
   - Documents are split into chunks (typically 256-1024 tokens)
   - Each chunk is converted to a vector embedding using models like OpenAI's text-embedding-3-small
   - Embeddings are stored in a vector database (ChromaDB, Pinecone, Weaviate)

2. Retrieval Phase:
   - User query is converted to an embedding
   - Semantic similarity search finds the most relevant chunks
   - Top-K chunks are retrieved (typically K=3-10)

3. Generation Phase:
   - Retrieved chunks are inserted into the prompt as context
   - LLM generates an answer grounded in the retrieved information
   - The answer should cite or reference the source documents

RAG benefits include reduced hallucinations, up-to-date knowledge, domain-specific expertise, 
and the ability to cite sources. Challenges include chunking strategy, retrieval quality, 
and context window limitations.
        """
    },
    {
        "title": "Vector Databases and Embeddings",
        "content": """
Vector databases are specialized database systems designed to store, index, and query high-dimensional 
vector embeddings efficiently. They are essential infrastructure for modern AI applications, 
particularly RAG systems.

Understanding Embeddings:
- Embeddings are numerical representations of text (or other data) in high-dimensional space
- Similar concepts have similar embeddings (closer in vector space)
- Dimensions typically range from 384 to 3072 depending on the model
- OpenAI's text-embedding-3-small produces 1536-dimensional vectors

Popular Vector Databases:

1. ChromaDB:
   - Open-source, easy to use, great for prototyping
   - Supports local and cloud deployment
   - Built-in support for metadata filtering

2. Pinecone:
   - Fully managed, highly scalable
   - Low-latency queries even at billions of vectors
   - Enterprise-grade security and compliance

3. Weaviate:
   - Open-source with managed cloud option
   - Supports hybrid search (vector + keyword)
   - GraphQL API and multiple language clients

4. Qdrant:
   - Open-source, written in Rust for performance
   - Advanced filtering capabilities
   - Supports sparse vectors and multi-tenancy

Similarity metrics used include cosine similarity (most common), Euclidean distance, 
and dot product. The choice depends on how embeddings are normalized.
        """
    },
    {
        "title": "Prompt Engineering Best Practices",
        "content": """
Prompt engineering is the practice of designing effective prompts to get desired outputs from LLMs. 
It's both an art and a science, requiring understanding of how models process and respond to inputs.

Core Techniques:

1. Zero-Shot Prompting:
   - Directly ask the model to perform a task without examples
   - Works well for simple, well-defined tasks
   - Example: "Translate the following English text to French: Hello, how are you?"

2. Few-Shot Prompting:
   - Provide examples of input-output pairs before the actual task
   - Helps the model understand the expected format and style
   - Typically 2-5 examples work well

3. Chain-of-Thought (CoT):
   - Ask the model to show its reasoning step-by-step
   - Significantly improves performance on complex tasks
   - Example: "Let's think step by step..."

4. Role Prompting:
   - Assign a persona to the model
   - Example: "You are an expert data scientist with 10 years of experience..."

5. Structured Output:
   - Request specific output formats (JSON, XML, Markdown)
   - Makes parsing and integration easier

Best Practices:
- Be specific and clear about what you want
- Break complex tasks into smaller steps
- Use delimiters to separate different parts of the prompt
- Iterate and test different phrasings
- Include negative examples (what NOT to do)
        """
    },
    {
        "title": "Fine-Tuning and RLHF",
        "content": """
Fine-tuning adapts pre-trained language models to specific tasks or domains. It involves 
continued training on a smaller, task-specific dataset to improve performance on that task.

Types of Fine-Tuning:

1. Full Fine-Tuning:
   - Updates all model parameters
   - Requires significant compute resources
   - Risk of catastrophic forgetting

2. Parameter-Efficient Fine-Tuning (PEFT):
   - LoRA (Low-Rank Adaptation): Adds small trainable matrices to attention layers
   - QLoRA: Quantized LoRA for reduced memory usage
   - Prefix Tuning: Adds trainable prefix tokens
   - Adapter layers: Inserts small trainable modules between frozen layers

RLHF (Reinforcement Learning from Human Feedback):

RLHF is a technique used to align LLMs with human preferences. The process involves:

1. Supervised Fine-Tuning (SFT):
   - Train on high-quality demonstrations
   - Creates an initial aligned model

2. Reward Model Training:
   - Collect human comparisons of model outputs
   - Train a model to predict human preferences

3. PPO Optimization:
   - Use Proximal Policy Optimization to maximize reward
   - Balance reward with staying close to original model (KL penalty)

Alternatives to RLHF include DPO (Direct Preference Optimization), RLAIF (using AI feedback), 
and Constitutional AI (Anthropic's approach using principles).
        """
    },
    {
        "title": "LLM Evaluation Metrics",
        "content": """
Evaluating LLMs is challenging because traditional metrics don't capture semantic quality. 
Multiple approaches exist depending on the use case.

Traditional Metrics (Limited Use):
- BLEU: Measures n-gram overlap, originally for translation
- ROUGE: Measures recall of n-grams, used for summarization
- Perplexity: Measures how well model predicts text, lower is better

Modern LLM Evaluation:

1. LLM-as-Judge:
   - Use a strong LLM (GPT-4) to evaluate outputs
   - Provides semantic understanding
   - Can evaluate multiple dimensions (helpfulness, harmlessness, honesty)

2. RAG-Specific Metrics (RAGAS):
   - Faithfulness: Is the answer grounded in the context?
   - Answer Relevancy: Is the answer relevant to the question?
   - Context Precision: Are relevant documents ranked higher?
   - Context Recall: Does context contain all needed information?

3. Benchmark Suites:
   - MMLU: Multitask language understanding
   - HellaSwag: Commonsense reasoning
   - HumanEval: Code generation
   - TruthfulQA: Factual accuracy

4. Human Evaluation:
   - Gold standard but expensive and slow
   - Often done through A/B testing or preference ranking
   - Important for validating automated metrics

Best practice is to combine multiple evaluation approaches: automated metrics for iteration, 
LLM-as-judge for semantic quality, and periodic human evaluation for validation.
        """
    },
    {
        "title": "Agents and Tool Use",
        "content": """
LLM agents are systems that use language models to reason about tasks and take actions. 
Unlike simple chatbots, agents can use tools, maintain state, and complete multi-step tasks.

Agent Components:

1. Planning/Reasoning:
   - ReAct pattern: Reasoning + Acting in interleaved steps
   - Chain-of-thought for complex problem decomposition
   - Tree-of-thought for exploring multiple solution paths

2. Tool Use:
   - Function calling: LLM outputs structured tool invocations
   - Common tools: web search, code execution, API calls, file operations
   - Tool descriptions help the model choose appropriate tools

3. Memory:
   - Short-term: Conversation history in context
   - Long-term: Vector stores, databases for persistent knowledge
   - Working memory: Scratchpads for intermediate results

Agent Frameworks:
- LangChain Agents: Flexible, many pre-built tools
- LangGraph: State machines for complex workflows
- AutoGPT: Autonomous goal-pursuing agent
- CrewAI: Multi-agent collaboration

Challenges with agents include reliability (hallucinated actions), safety (unintended actions), 
cost (many LLM calls), and latency. Production agents need robust error handling, 
human-in-the-loop for sensitive actions, and comprehensive logging.
        """
    },
    {
        "title": "Chunking Strategies for RAG",
        "content": """
Chunking is the process of splitting documents into smaller pieces for embedding and retrieval. 
The chunking strategy significantly impacts RAG performance.

Common Chunking Methods:

1. Fixed-Size Chunking:
   - Split by character count or token count
   - Simple and predictable
   - May break semantic units
   - Typical sizes: 256-1024 tokens with 10-20% overlap

2. Recursive Character Splitting:
   - Uses hierarchy of separators (paragraphs, sentences, words)
   - Tries to keep semantic units together
   - LangChain's default approach
   - Better than fixed-size for most use cases

3. Semantic Chunking:
   - Uses embeddings to find natural breakpoints
   - Groups semantically similar content
   - More compute-intensive
   - Better retrieval quality

4. Document-Structure Aware:
   - Uses document structure (headers, sections)
   - Preserves document hierarchy
   - Requires parsing document format
   - Works well for structured documents

5. Agentic Chunking:
   - Uses LLM to determine optimal boundaries
   - Can add summaries or context to chunks
   - Most expensive but highest quality

Choosing Chunk Size:
- Smaller chunks (256 tokens): Better precision, may lose context
- Larger chunks (1024+ tokens): Better context, may include irrelevant info
- Consider your context window and typical query complexity

Overlap is important to maintain context across chunk boundaries. 
Typical overlap is 10-20% of chunk size.
        """
    }
]

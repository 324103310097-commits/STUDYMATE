import os
import numpy as np
from flask import Flask, request, jsonify
from PyPDF2 import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch
import faiss

app = Flask(__name__)

# Initialize IBM Granite model
model_path = "ibm-granite/granite-3.2-2b-instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map=device,
    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Initialize FAISS index and documents list
index = None
documents = []

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def build_faiss_index(texts):
    """Build a FAISS index from a list of texts."""
    embeddings = np.array([tokenizer.encode(text, add_special_tokens=False) for text in texts], dtype=np.float32)
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings)
    return faiss_index

def generate_answer(query):
    """Generate an answer using the IBM Granite model."""
    conv = [{"role": "user", "content": query}]
    input_ids = tokenizer(conv, return_tensors="pt", padding=True, truncation=True).to(device)
    set_seed(42)
    output = model.generate(
        **input_ids,
        max_new_tokens=8192,
    )
    prediction = tokenizer.decode(output[0, input_ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return prediction

@app.route('/upload', methods=['POST'])
def upload_pdf():
    """Handle PDF upload and build FAISS index."""
    global index, documents
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Save the uploaded PDF
    file_path = os.path.join('uploads', file.filename)
    os.makedirs('uploads', exist_ok=True)
    file.save(file_path)

    # Extract text and build index
    text = extract_text_from_pdf(file_path)
    sentences = text.split('\n')
    documents.extend(sentences)
    index = build_faiss_index(documents)

    return jsonify({'message': 'File uploaded and index built successfully'}), 200

@app.route('/query', methods=['POST'])
def query():
    """Handle user query and return semantic search results."""
    if index is None:
        return jsonify({'error': 'No index available. Please upload a PDF first.'}), 400

    query_text = request.json.get('query')
    if not query_text:
        return jsonify({'error': 'No query provided'}), 400

    # Encode query and search in FAISS index
    query_embedding = np.array([tokenizer.encode(query_text, add_special_tokens=False)], dtype=np.float32)
    k = 3  # Number of top results to return
    distances, indices = index.search(query_embedding, k)

    # Retrieve and return the most similar documents
    results = []
    for i in range(k):
        idx = indices[0][i]
        if idx != -1:  # Ensure valid index
            results.append({
                'document': documents[idx],
                'distance': distances[0][i]
            })

    # Generate answer using IBM Granite model
    answer = generate_answer(query_text)

    return jsonify({'results': results, 'answer': answer}), 200

if __name__ == '__main__':
    app.run(debug=True)
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>StudyMate - AI-Powered Academic Assistant</title>
    <style>
        /* Reset default margin and padding */
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        /* Body and layout */
        body {
            font-family: 'Arial', sans-serif;
            line-height: 1.6;
            background-color: #f4f4f9;
            color: #333;
        }

        /* Container for centering content */
        .container {
            width: 80%;
            margin: 0 auto;
        }

        /* Header styles */
        header {
            background-color: #4CAF50;
            color: white;
            padding: 20px 0;
        }

        header h1 {
            display: inline;
            font-size: 2.5rem;
        }

        header nav {
            float: right;
            margin-top: 10px;
        }

        header nav ul {
            list-style: none;
        }

        header nav ul li {
            display: inline;
            margin-left: 20px;
        }

        header nav ul li a {
            color: white;
            text-decoration: none;
            font-size: 1.1rem;
        }

        header nav ul li a:hover {
            text-decoration: underline;
        }

        /* Hero section */
        #hero {
            background: url('hero-image.jpg') no-repeat center center/cover;
            color: white;
            text-align: center;
            padding: 100px 0;
        }

        #hero h2 {
            font-size: 3rem;
            margin-bottom: 20px;
        }

        #hero p {
            font-size: 1.2rem;
            margin-bottom: 30px;
        }

        #hero .btn {
            background-color: #333;
            color: white;
            padding: 10px 20px;
            text-decoration: none;
            font-size: 1.1rem;
            border-radius: 5px;
        }

        #hero .btn:hover {
            background-color: #555;
        }

        /* Features section */
        #features {
            background-color: white;
            padding: 50px 0;
            text-align: center;
        }

        #features h2 {
            font-size: 2.5rem;
            margin-bottom: 30px;
        }

        .feature {
            margin-bottom: 30px;
        }

        .feature h3 {
            font-size: 2rem;
            margin-bottom: 10px;
        }

        .feature p {
            font-size: 1.1rem;
            color: #666;
        }

        /* Footer styles */
        footer {
            background-color: #333;
            color: white;
            text-align: center;
            padding: 20px 0;
        }

        footer p {
            font-size: 1rem;
        }
    </style>
</head>
<body>
    <header>
        <div class="container">
            <h1>StudyMate</h1>
            <nav>
                <ul>
                    <li><a href="#features">Features</a></li>
                    <li><a href="#about">About</a></li>
                    <li><a href="#contact">Contact</a></li>
                </ul>
            </nav>
        </div>
    </header>

    <section id="hero">
        <div class="container">
            <h2>Your AI-Powered Academic Assistant</h2>
            <p>Interact with your study materials in a conversational, question-answering format.</p>
            <a href="#contact" class="btn">Get Started</a>
        </div>
    </section>

    <section id="features">
        <div class="container">
            <h2>Key Features</h2>
            <div class="feature">
                <h3>Conversational Q&A</h3>
                <p>Ask natural-language questions and receive contextual answers grounded in your uploaded study materials.</p>
            </div>
            <div class="feature">
                <h3>Accurate Text Extraction</h3>
                <p>Efficiently extracts and chunks content from multiple PDFs using PyMuPDF for high-quality downstream processing.</p>
            </div>
            <div class="feature">
                <h3>Semantic Search</h3>
                <p>Retrieves the most relevant text chunks using SentenceTransformers and FAISS for precise question matching.</p>
            </div>
        </div>
    </section>

    <footer>
        <div class="container">
            <p>&copy; 2025 StudyMate. All rights reserved.</p>
        </div>
    </footer>
</body>
</html>
var = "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"

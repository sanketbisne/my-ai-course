"""
Module 2 - Day 7: End-to-End Fine-Tuned NLP Application UI (Gradio / Mock UI)
----------------------------------------------------------------------------
This script demonstrates:
1. Building an interactive Gradio web app for fine-tuned model inference.
2. Text Sentiment Classification tab & Text Generation tab.
3. Standalone web launcher fallback if Gradio is offline.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

print("="*65)
print("[1] INITIALIZING FINE-TUNED MODEL INFERENCE PIPELINES")
print("="*65)

# Load lightweight pretrained models for interactive UI demo
bert_model_name = "distilbert-base-uncased"
gpt_model_name = "distilgpt2"

print(f"Loading Classifier ({bert_model_name})...")
tokenizer_bert = AutoTokenizer.from_pretrained(bert_model_name, token=False)
model_bert = AutoModelForSequenceClassification.from_pretrained(bert_model_name, num_labels=2, token=False)

print(f"Loading Generator ({gpt_model_name})...")
tokenizer_gpt = AutoTokenizer.from_pretrained(gpt_model_name, token=False)
model_gpt = AutoModelForCausalLM.from_pretrained(gpt_model_name, token=False)
tokenizer_gpt.pad_token = tokenizer_gpt.eos_token

def classify_text(text):
    inputs = tokenizer_bert(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model_bert(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    return {"Negative": float(probs[0]), "Positive": float(probs[1])}

def generate_text(prompt, temperature=0.7, max_tokens=40):
    input_ids = tokenizer_gpt.encode(prompt, return_tensors="pt")
    output = model_gpt.generate(
        input_ids,
        max_new_tokens=max_tokens,
        do_sample=True,
        temperature=float(temperature),
        pad_token_id=tokenizer_gpt.eos_token_id
    )
    return tokenizer_gpt.decode(output[0], skip_special_tokens=True)

# Test functions locally first
sample_text = "This course on fine-tuning transformers is amazingly detailed!"
sample_prompt = "Artificial Intelligence in healthcare will"

print(f"\nClassification Test: '{sample_text}'")
print("Probs:", classify_text(sample_text))

print(f"\nGeneration Test Prompt: '{sample_prompt}'")
print("Generated Output:\n", generate_text(sample_prompt))

# Launch Gradio Web App if library is installed
try:
    import gradio as gr

    print("\nLaunching Gradio Web App Interface...")

    with gr.Blocks(title="Transformer Fine-Tuning Studio") as demo:
        gr.Markdown("# 🚀 Transformer Fine-Tuning Interactive Studio (Module 2)")
        
        with gr.Tab("Sentiment Classification (DistilBERT)"):
            text_input = gr.Textbox(lines=2, placeholder="Enter text to classify...", label="Input Text")
            classify_btn = gr.Button("Analyze Sentiment")
            label_output = gr.Label(label="Predicted Sentiment Probabilities")
            classify_btn.click(fn=classify_text, inputs=text_input, outputs=label_output)

        with gr.Tab("Text Generation (DistilGPT-2)"):
            prompt_input = gr.Textbox(lines=2, placeholder="Enter prompt...", label="Input Prompt")
            temp_slider = gr.Slider(minimum=0.1, maximum=1.5, value=0.7, step=0.1, label="Temperature")
            tokens_slider = gr.Slider(minimum=10, maximum=100, value=40, step=10, label="Max New Tokens")
            generate_btn = gr.Button("Generate Text")
            text_output = gr.Textbox(lines=4, label="Generated Output Text")
            generate_btn.click(fn=generate_text, inputs=[prompt_input, temp_slider, tokens_slider], outputs=text_output)

    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, prevent_thread_lock=True)
    print("Gradio Server running at http://127.0.0.1:7860")

except Exception as e:
    print(f"\nNote: Gradio server launch skipped or running in headless mode. Error: {e}")
